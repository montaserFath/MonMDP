"""PPO (Stable-Baselines3) for Mon-MDPs: the plant-watering env with any monitor (binary, room, ...), optionally a
RewardSchedule.

Generic over the monitor, read from its spaces:
- monitor actions: the policy is one categorical over n_mdp * n_mon joint actions (index = mdp + n_mdp * monitor, as
  the DQN agent): 12 for the binary monitor (on / off), 6 for the room monitor (a single no-op monitor action).
- monitor state: fed to the networks only if it carries information (monitor observation Discrete(n) with n > 1, e.g.
  the room monitor: 1 = the agent is in the monitored room). Its one-hot is appended to the CNN features before the
  512-unit layer, as the DQN MonRoomCNN does. The binary monitor's default observation is Discrete(1) (empty), so
  its networks see obs["mdp"] only, as the DQN MonQCNN.

The env reward is only observed when the monitor observes it (NaN otherwise). Unobserved rewards are filled in with a reward model
(src/reward.py RewardNet) fit on the observed transitions of the current rollout only (no replay buffer):

1. During the rollout the env adapter returns monitor reward + true env reward if observed, else + 0 (placeholder),
   and RewardModelCallback records which steps were observed.
2. In `on_rollout_end` (SB3 calls it after computing returns / advantages and before the PPO update) the reward
   model is fit on the observed steps, its prediction r_hat(s, a) is ADDED to the stored reward of every unobserved
   step (adding keeps the monitor reward and SB3's truncation bootstrap term), and returns / advantages are
   recomputed. Observed steps keep their true reward (the DQN critic replaces those with predictions too).

The networks use the Q-network's CNN body, so without a monitor state `policy_network_<seed>` (obs -> joint-action
logits) is an nn.Sequential with the layout of `q_network_<seed>` and the plasticity tools apply unchanged; with a
monitor state it is a MonObsNet (forward(obs, monitor_obs=None), monitor state 0 if not given). Logs use the MonExperiment formats:
training_episode_stats_<seed>.npz, training_joint_reward_<seed>.npy, evaluation_joint_reward_<seed>.npy,
checkpoints_<k>/ every `testing_frequency` env steps.
"""
import copy
import os

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv

from src.reward import RewardNet
from src.utils import cantor_pairing
from src.wrappers.nonstationary_wrappers import RewardSchedule


def find_wrapper(env, cls):
    """the first wrapper of type `cls` in a gymnasium wrapper stack, or None"""
    while env is not None:
        if isinstance(env, cls):
            return env
        env = getattr(env, "env", None)
    return None


class MonJointActionAdapter(gym.Wrapper):
    """Mon-MDP env (dict obs / action / reward) -> single-agent env SB3 can train on.

    action:      Discrete(n_mdp * n_mon), joint index i -> {"mdp": i % n_mdp, "monitor": i // n_mdp}
                 (n_mon = 1, e.g. the room monitor: the policy only picks env actions)
    observation: obs["mdp"] as float32 Box(0, 1): the env declares uint8 but emits floats, and SB3 would treat a
                 uint8 (C, H, W) Box as an image and divide it by 255. If the monitor observation is Discrete(n),
                 n > 1: Dict({"mdp": that Box, "monitor": Discrete(n)}) (SB3 one-hot encodes "monitor").
    reward:      monitor reward + (true env reward if the monitor was on, else 0: filled in later by the reward model)
    info:        + reward_observed, mon_reward, mdp_action, mon_action (mdp_reward = true env reward, task_idx,
                 n_changes come from the wrappers below)
    """

    def __init__(self, env):
        super().__init__(env)
        self.n_mdp = env.action_space["mdp"].n
        self.n_mon = env.action_space["monitor"].n
        self.action_space = spaces.Discrete(self.n_mdp * self.n_mon)
        mdp_space = spaces.Box(0.0, 1.0, env.observation_space["mdp"].shape, np.float32)
        mon_space = env.observation_space["monitor"]
        if not isinstance(mon_space, spaces.Discrete):
            raise NotImplementedError(f"monitor observation {mon_space}: only Discrete monitor states are supported")
        self.n_mon_obs = int(mon_space.n)
        self.use_monitor_obs = self.n_mon_obs > 1
        self.observation_space = (spaces.Dict({"mdp": mdp_space, "monitor": spaces.Discrete(self.n_mon_obs)})
                                  if self.use_monitor_obs else mdp_space)

    def _obs(self, obs):
        mdp = np.asarray(obs["mdp"], dtype=np.float32)
        return {"mdp": mdp, "monitor": int(obs["monitor"])} if self.use_monitor_obs else mdp

    def joint_to_dict(self, i: int) -> dict:
        i = int(i)
        return {"mdp": i % self.n_mdp, "monitor": i // self.n_mdp}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._obs(obs), info

    def step(self, action):
        act = self.joint_to_dict(action)
        obs, reward, terminated, truncated, info = self.env.step(act)
        observed = not np.isnan(reward["mdp"])
        r = float(reward["monitor"]) + (float(reward["mdp"]) if observed else 0.0)
        info = {**info, "reward_observed": observed, "mon_reward": float(reward["monitor"]),
                "mdp_action": act["mdp"], "mon_action": act["monitor"]}
        return self._obs(obs), r, terminated, truncated, info


class MonCNNExtractor(BaseFeaturesExtractor):
    """The Q-network's CNN body (src/network.py CNN without its last Linear): shared by the policy and value heads.
    With a Dict observation the one-hot monitor state is appended to the conv features before the Linear layer
    (src/network.py CNN with add_monitor_obs)"""

    def __init__(self, observation_space: spaces.Space, kernel_size_0: int = 5, kernel_size_1: int = 3,
                 stride_0: int = 1, stride_1: int = 1, output_channels: int = 64, features_dim: int = 512):
        super().__init__(observation_space, features_dim)
        self.with_monitor = isinstance(observation_space, spaces.Dict)
        mdp_space = observation_space["mdp"] if self.with_monitor else observation_space
        self.n_mon_obs = int(observation_space["monitor"].n) if self.with_monitor else 0
        c, h, _ = mdp_space.shape
        out_0 = (h - kernel_size_0) // stride_0 + 1
        out_1 = (out_0 - kernel_size_1) // stride_1 + 1
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(c, 32, kernel_size_0, stride=stride_0),
            torch.nn.ReLU(),
            torch.nn.Conv2d(32, output_channels, kernel_size_1, stride=stride_1),
            torch.nn.ReLU(),
            torch.nn.Flatten(),
            torch.nn.Linear(out_1 * out_1 * output_channels + self.n_mon_obs, features_dim),
            torch.nn.ReLU(),
        )

    def forward(self, obs) -> torch.Tensor:
        if not self.with_monitor:
            return self.net(obs)
        mdp = obs["mdp"]  # SB3 one-hots the monitor state: (N, n) in rollouts, (N, 1, n) in training minibatches
        return self.net[5:](torch.cat((self.net[:5](mdp), obs["monitor"].float().reshape(len(mdp), -1)), 1))


class MonObsNet(torch.nn.Module):
    """Stand-alone policy / value network with a monitor state: `model` = CNN body + head (the extractor layout),
    forward(obs, monitor_obs) with monitor_obs a one-hot (N, n) or indices (N,) / (N, 1); None = monitor state 0"""

    def __init__(self, body, head, n_mon_obs: int):
        super().__init__()
        self.model = torch.nn.Sequential(*body, head)
        self.n_mon_obs = n_mon_obs

    def forward(self, obs: torch.Tensor, monitor_obs=None) -> torch.Tensor:
        if monitor_obs is None:
            monitor_obs = torch.zeros(len(obs), dtype=torch.long, device=obs.device)
        monitor_obs = torch.as_tensor(monitor_obs, device=obs.device)
        if monitor_obs.dim() == 1 or monitor_obs.shape[-1] != self.n_mon_obs:
            monitor_obs = torch.nn.functional.one_hot(monitor_obs.long().reshape(-1), self.n_mon_obs)
        return self.model[5:](torch.cat((self.model[:5](obs), monitor_obs.float()), 1))


class RewardModelCallback(BaseCallback):
    """Fit the reward model on the rollout's observed transitions and fill in the unobserved rewards (see module doc)"""

    def __init__(self, reward_model: RewardNet, n_mdp: int, epochs: int = 5, batch_size: int = 128):
        super().__init__()
        self.rm = reward_model
        self.n_mdp = n_mdp
        self.epochs = epochs
        self.batch_size = batch_size
        self.observed = None
        self.true_reward = None
        self.history = {"n_observed": [], "rm_loss": [], "imputed_mean": []}

    def _on_rollout_start(self) -> None:
        buf = self.model.rollout_buffer
        self.observed = np.zeros((buf.buffer_size, buf.n_envs), dtype=bool)
        self.true_reward = np.zeros((buf.buffer_size, buf.n_envs), dtype=np.float32)

    def _on_step(self) -> bool:
        pos = self.model.rollout_buffer.pos  # on_step runs before rollout_buffer.add: pos is this step's row
        for i, info in enumerate(self.locals["infos"]):
            if info.get("reward_observed", False):
                self.observed[pos, i] = True
                self.true_reward[pos, i] = info["mdp_reward"]
        return True

    def _fit(self, obs: torch.Tensor, act: torch.Tensor, rew: torch.Tensor) -> float:
        losses = []
        n = len(obs)
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                batch = {"real_reward_idx": list(range(len(idx))), "mdp_obs": obs[idx], "mdp_action": act[idx],
                         "mdp_reward": rew[idx]}
                losses.append(self.rm.optimize_reward_model(batch))
        return float(np.mean(losses)) if losses else float("nan")

    def _on_rollout_end(self) -> None:
        buf = self.model.rollout_buffer
        device = self.rm._device
        mdp_act = (buf.actions[..., 0].astype(np.int64) % self.n_mdp)  # (n_steps, n_envs)
        seen = self.observed
        mdp_obs = buf.observations["mdp"] if isinstance(buf.observations, dict) else buf.observations
        loss = float("nan")
        if seen.any():
            obs = torch.as_tensor(mdp_obs[seen], dtype=torch.float32, device=device)
            act = torch.as_tensor(mdp_act[seen], device=device).unsqueeze(1)
            rew = torch.as_tensor(self.true_reward[seen], device=device).unsqueeze(1)
            loss = self._fit(obs, act, rew)
        unseen = ~seen
        imputed = float("nan")
        if unseen.any():
            obs = torch.as_tensor(mdp_obs[unseen], dtype=torch.float32, device=device)
            act = torch.as_tensor(mdp_act[unseen], device=device).unsqueeze(1)
            with torch.no_grad():
                r_hat = self.rm(obs).gather(1, act).squeeze(1).cpu().numpy()
            buf.rewards[unseen] += r_hat
            imputed = float(r_hat.mean())
            buf.compute_returns_and_advantage(last_values=self.locals["values"], dones=self.locals["dones"])
        self.history["n_observed"].append(int(seen.sum()))
        self.history["rm_loss"].append(loss)
        self.history["imputed_mean"].append(imputed)
        self.logger.record("reward_model/loss", loss)
        self.logger.record("reward_model/observed_fraction", float(seen.mean()))
        self.logger.record("reward_model/imputed_mean", imputed)


def actor_critic_networks(policy) -> tuple:
    """(policy logits network, value network) as stand-alone CPU networks: nn.Sequential with the layout of
    `q_network_<seed>`, or MonObsNet if the networks also see the monitor state"""
    ext = policy.features_extractor
    nets = []
    for head in (policy.action_net, policy.value_net):
        body = list(copy.deepcopy(ext.net))
        net = (MonObsNet(body, copy.deepcopy(head), ext.n_mon_obs) if ext.with_monitor
               else torch.nn.Sequential(*body, copy.deepcopy(head)))
        nets.append(net.cpu())
    return tuple(nets)


class MonLogCallback(BaseCallback):
    """Episode statistics, checkpoints and evaluation in the MonExperiment file formats"""

    def __init__(self, log_dir: str, seed: int, testing_frequency: int, testing_episodes: int, gamma: float,
                 reward_model: RewardNet, rm_callback: RewardModelCallback, eval_env):
        super().__init__()
        self.log_dir = log_dir if log_dir.endswith("/") else log_dir + "/"
        self.seed = seed
        self.freq = int(testing_frequency)
        self.testing_episodes = int(testing_episodes)
        self.gamma = gamma
        self.rm = reward_model
        self.rm_cb = rm_callback
        self.eval_env = eval_env
        self.n_checkpoints = 0
        self.n_episodes = 0
        self.stats = {k: [] for k in ("monitor_actions", "env_return", "monitor_return", "task_idx", "n_changes")}
        self.joint_reward = {}
        self.eval_joint_reward = {}
        self.current = None

    def _on_training_start(self) -> None:
        n_envs = self.training_env.num_envs
        self.current = [{"mon": 0, "env": 0.0, "cost": 0.0, "joint": []} for _ in range(n_envs)]
        self._checkpoint()

    def _on_step(self) -> bool:
        for i, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
            ep = self.current[i]
            ep["mon"] += int(info["mon_action"])
            ep["env"] += info["mdp_reward"]
            ep["cost"] += info["mon_reward"]
            ep["joint"].append(info["mdp_reward"] + info["mon_reward"])
            if done:
                self.stats["monitor_actions"].append(ep["mon"])
                self.stats["env_return"].append(ep["env"])
                self.stats["monitor_return"].append(ep["cost"])
                self.stats["task_idx"].append(info.get("task_idx", -1))
                self.stats["n_changes"].append(info.get("n_changes", -1))
                self.joint_reward[self.n_episodes] = np.asarray(ep["joint"], dtype=np.float32)
                self.n_episodes += 1
                self.current[i] = {"mon": 0, "env": 0.0, "cost": 0.0, "joint": []}
        if self.num_timesteps >= self.freq * self.n_checkpoints:
            self._checkpoint()
        return True

    def _on_training_end(self) -> None:
        self._save_logs()
        self._save_networks(self.log_dir)
        self.model.save(self.log_dir + f"ppo_model_{self.seed}.zip")

    # ---------------------------------------------------------------- helpers
    def _save_networks(self, folder: str) -> None:
        os.makedirs(folder, exist_ok=True)
        pi, v = actor_critic_networks(self.model.policy)
        torch.save(pi, folder + f"policy_network_{self.seed}")
        torch.save(v, folder + f"value_network_{self.seed}")
        self.rm.save(seed=self.seed, file_name=folder)
        np.savez(folder + f"reward_model_rollout_stats_{self.seed}.npz",
                 **{k: np.asarray(v) for k, v in self.rm_cb.history.items()})

    def _save_logs(self) -> None:
        np.savez(self.log_dir + f"training_episode_stats_{self.seed}.npz",
                 **{k: np.asarray(v) for k, v in self.stats.items()})
        np.save(self.log_dir + f"training_joint_reward_{self.seed}.npy", self.joint_reward)
        np.save(self.log_dir + f"evaluation_joint_reward_{self.seed}.npy", self.eval_joint_reward)

    def _evaluate(self) -> np.ndarray:
        """greedy policy for `testing_episodes` episodes on the training env's current reward table"""
        train_sched = find_wrapper(self.training_env.envs[0], RewardSchedule)
        eval_sched = find_wrapper(self.eval_env, RewardSchedule)
        if train_sched is not None and eval_sched is not None:
            eval_sched._apply(train_sched.task_idx)
            eval_sched.set_schedule_paused(True)
        returns = []
        for ep in range(self.testing_episodes):
            obs, _ = self.eval_env.reset(seed=cantor_pairing(self.seed, ep))
            ret, t = 0.0, 0
            while True:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, _, term, trunc, info = self.eval_env.step(action)
                ret += self.gamma ** t * (info["mdp_reward"] + info["mon_reward"])
                t += 1
                if term or trunc:
                    break
            returns.append(ret)
        return np.asarray(returns)

    def _checkpoint(self) -> None:
        self._save_networks(self.log_dir + f"checkpoints_{self.n_checkpoints}/")
        self.eval_joint_reward[self.n_episodes] = self._evaluate()
        self._save_logs()
        self.n_checkpoints += 1


def train_ppo(cfg, make_env, train_dir: str) -> None:
    """Train PPO on `make_env(cfg)` (the full Mon-MDP wrapper stack) with the settings of configs/agent/ppo.yaml"""
    p, ex = cfg.agent.ppo, cfg.experiment
    seed = int(ex.rng_seed)
    if float(ex.get("error_log_frequency", 0) or 0) > 0:
        raise ValueError("experiment.error_log_frequency > 0 (src/online_errors.py) is DQN-only; set it to 0 for PPO")
    if "OMP_NUM_THREADS" not in os.environ:  # the nets are small: torch's default (all cores) made the CPU run ~25x
        torch.set_num_threads(2)            # slower on a shared node (13 min vs 31 s for 8k steps)

    probe = make_env(cfg)
    rm_kwargs = {k: v for k, v in cfg.agent.reward_model.items()}
    reward_model = RewardNet(probe.observation_space["mdp"], probe.action_space["mdp"], **rm_kwargs)
    reward_model.reset()
    n_mdp = probe.action_space["mdp"].n
    probe.close()

    vec_env = DummyVecEnv([lambda: MonJointActionAdapter(make_env(cfg)) for _ in range(int(p.n_envs))])
    eval_env = MonJointActionAdapter(make_env(cfg))
    policy_cls = "MultiInputPolicy" if isinstance(vec_env.observation_space, spaces.Dict) else "MlpPolicy"
    model = PPO(
        policy_cls, vec_env, learning_rate=float(p.lr), n_steps=int(p.n_steps), batch_size=int(p.batch_size),
        n_epochs=int(p.n_epochs), gamma=float(p.gamma), gae_lambda=float(p.gae_lambda), clip_range=float(p.clip_range),
        ent_coef=float(p.ent_coef), vf_coef=float(p.vf_coef), max_grad_norm=float(p.max_grad_norm),
        policy_kwargs=dict(features_extractor_class=MonCNNExtractor, net_arch=[], normalize_images=False,
                           features_extractor_kwargs=dict(kernel_size_0=int(p.kernel_size_0),
                                                          kernel_size_1=int(p.kernel_size_1),
                                                          stride_0=int(p.stride_0), stride_1=int(p.stride_1))),
        seed=seed, device=str(p.device), verbose=0,
    )
    rm_cb = RewardModelCallback(reward_model, n_mdp, epochs=int(p.rm_epochs), batch_size=int(p.rm_batch_size))
    log_cb = MonLogCallback(train_dir, seed, ex.testing_frequency, ex.testing_episodes, float(p.gamma),
                            reward_model, rm_cb, eval_env)
    model.learn(total_timesteps=int(float(ex.training_timesteps)), callback=[rm_cb, log_cb])
    vec_env.close()
    eval_env.close()
