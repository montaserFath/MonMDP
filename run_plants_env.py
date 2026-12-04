"""Train/evaluate/Plot in Plants watering environments.

Agents: DQN (default, configs/agent/q_learning.yaml) or PPO (`agent=ppo`, configs/agent/ppo.yaml, src/ppo_mon.py).
"""
import gymnasium as gym
import os
import hydra
from omegaconf import DictConfig, OmegaConf

from src.actor import MonEpsilonGreedyOneAction
from src.critic import MonQCNN, MonRoomCNN
from src.experiment import MonExperiment
from src.wrappers.env_wrappers import WallObs, WindowViewObs, MultiChannel
from src.wrappers.monitor_wrappers import BinaryMonitor, RoomMonitor
from src.wrappers.nonstationary_wrappers import RewardSchedule

EVAL = False
LOG_DIR = "models/9_9/Plants/reward_model/env_0.0/eps_1.0/q_lr_1.0/reward_lr_1.0/"


def nonstationary_cfg(cfg: DictConfig):
    """the nonstationary config if enabled, else None (validated: `F` in YAML is the truthy string "F")"""
    ns_cfg = cfg.get("nonstationary")
    if ns_cfg is None or not ns_cfg.enabled:
        return None
    if not isinstance(ns_cfg.vary_monitor_cost, bool):
        raise ValueError(f"nonstationary.vary_monitor_cost must be true/false, got {ns_cfg.vary_monitor_cost!r}")
    return ns_cfg


def make_env(cfg: DictConfig):
    """The full Mon-MDP wrapper stack: plant env -> walls / window / channels -> monitor -> [RewardSchedule]"""
    agent_start_pos = None if cfg.monitor.id == "RoomMonitor" else cfg.environment.agent_start_pos
    env = gym.make(
        cfg.environment.id,
        grid_size=cfg.environment.grid_size,
        n_plants=cfg.environment.n_plants,
        plants_dryness_prob=cfg.environment.plants_dryness_prob,
        dry_difference=cfg.environment.dry_difference,
        agent_start_pos=agent_start_pos,
        max_episode_steps=cfg.environment.max_episode_steps,
        add_new_plants=cfg.environment.add_new_plants,
        add_more_plants=cfg.environment.add_more_plants,
    )
    env = WallObs(env, grid_size=cfg.environment.grid_size, n_walls=cfg.environment.n_walls)
    env = WindowViewObs(env, window_size=cfg.environment.window_size)
    env = MultiChannel(env, normalize_obs=True)
    if cfg.monitor.id == "RoomMonitor":
        env = RoomMonitor(env, full_monitor=False, **cfg.monitor)
    else:
        env = BinaryMonitor(env, full_monitor=False, **cfg.monitor)
    ns_cfg = nonstationary_cfg(cfg)
    if ns_cfg is not None:  # change the reward every `period_timesteps` env steps
        env = RewardSchedule(
            env,
            tables=OmegaConf.to_container(ns_cfg.tables, resolve=True),
            period_timesteps=ns_cfg.period_timesteps,
            order=ns_cfg.order,
            vary_monitor_cost=ns_cfg.vary_monitor_cost,
            seed=ns_cfg.seed,
        )
    return env


def results_dir(cfg: DictConfig, algo: str) -> str:
    """Results folder: every setting that changes between runs is in the path, or runs with the same seed collide"""
    dry, window_size = cfg.environment.plants_dryness_prob, cfg.environment.window_size
    room = "3_room/" if cfg.monitor.id == "RoomMonitor" else ""
    if algo == "ppo":
        p = cfg.agent.ppo
        train_dir = "general_models/Plants/ppo/10_10_channel/dry_{}/{}window_{}/lr_{}/reward_lr_{}/".format(
            dry, room, window_size, p.lr, cfg.agent.reward_model.lr)
    else:
        q_lr, reward_lr, eps_decay = cfg.agent.critic.lr, cfg.agent.critic.reward_model.lr, cfg.agent.actor.eps_decay
        train_dir = "general_models/Plants/" + "/" + str(cfg.agent.critic.strategy) + "/10_10_channel/dry_{}/".format(dry)
        train_dir += room + "/window_{}/eps_decay_{}/q_lr_{}/reward_lr_{}/".format(window_size, eps_decay, q_lr, reward_lr)
    ns_cfg = nonstationary_cfg(cfg)
    if ns_cfg is not None:  # keep non-stationary runs apart from the stationary baseline
        train_dir += "nonstationary/period_{}_{}_varymon_{}/".format(
            ns_cfg.period_timesteps, ns_cfg.order, ns_cfg.vary_monitor_cost
        )
    if algo == "ppo":
        p = cfg.agent.ppo
        train_dir += "nsteps_{}_ent_{}/".format(int(p.n_steps), p.ent_coef)
        if int(p.n_envs) != 1:
            train_dir += "nenvs_{}/".format(int(p.n_envs))
    else:  # replay size / training interval differ between experiments (e.g. scaled to the reward-change period)
        buffer_size, train_every = int(float(cfg.experiment.replay_buffer_size)), int(cfg.experiment.train_every_episodes)
        if (buffer_size, train_every) != (1_000_000, 20):
            train_dir += "buf_{}_every_{}/".format(buffer_size, train_every)
    # run length: the earlier runs are all 1M steps and have no steps folder; longer / shorter runs get their own
    steps = int(float(cfg.experiment.training_timesteps))
    if steps != 1_000_000:
        train_dir += "steps_{}/".format(steps)
    return train_dir


@hydra.main(version_base=None, config_path="configs", config_name="default")
def run_monitor(cfg: DictConfig) -> None:
    """Run env"""
    algo = str(cfg.agent.get("algo", "dqn"))
    train_dir = results_dir(cfg, algo)
    # never overwrite a finished or running run of the same setting and seed by accident (+overwrite=true to allow)
    first_ckpt = "checkpoints_0/{}_{}".format("policy_network" if algo == "ppo" else "q_network", cfg.experiment.rng_seed)
    if not EVAL and os.path.exists(train_dir + first_ckpt) and not cfg.get("overwrite", False):
        raise FileExistsError(f"{train_dir} already has results for seed {cfg.experiment.rng_seed}; "
                              "pass +overwrite=true to replace them")
    os.makedirs(train_dir, exist_ok=True)

    if algo == "ppo":
        if cfg.monitor.id == "RoomMonitor":
            raise NotImplementedError("PPO uses obs['mdp'] only; the room monitor needs the monitor obs (DQN only)")
        from src.ppo_mon import train_ppo  # stable-baselines3 is only needed for PPO

        train_ppo(cfg, make_env, train_dir)
        return

    env = make_env(cfg)
    critic_cls = MonRoomCNN if cfg.monitor.id == "RoomMonitor" else MonQCNN
    critic = critic_cls(
        cfg.environment.id,
        env.observation_space,
        env.action_space,
        dir_name=train_dir,
        **cfg.agent.critic,
    )
    actor = MonEpsilonGreedyOneAction(critic, train=not EVAL, **cfg.agent.actor)
    experiment = MonExperiment(
        env,
        actor,
        critic,
        log_dir=LOG_DIR if EVAL else train_dir,
        replay_buffer=True,
        **cfg.experiment,
    )
    experiment.train()


if __name__ == "__main__":
    run_monitor()
