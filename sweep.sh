#!/bin/bash
# Run a grid of settings x seeds in ONE job, each run its own python process, all sharing one GPU through CUDA MPS
# (or CPU only).
#
# Why MPS: without it the processes time-slice the GPU and each one slows down almost in proportion to their number.
# Measured on an H200 (bench_gpu_share.sh, jobs 10995 / 10996, 1 cpu thread per process):
#   processes   no MPS: ms/update each, updates/s     MPS: ms/update each, updates/s
#        1            4.4                 226                4.4                227
#       12           29.7                 404 (1.8x)         4.1               2927 (13x)
# With MPS the GPU was only 49% busy at 12 processes (~0.9 GB GPU memory each): the cpus (1 per run) are the limit,
# not the GPU. A rocky node has 112 cpus / 8 GPUs; 24 cpus per job -> 23 runs at once on one GPU.
#
# Settings per reward-change period P (PERIODS):
#   nonstationary reward, monitor cost fixed    (VARYMON contains false)
#   nonstationary reward, monitor cost varies   (VARYMON contains true)
#   stationary reward, same buffer / interval   (STATIONARY=1, the matched control)
# plus, if BASELINE=1, one stationary run with the default buffer (1e6) / train every 20 episodes.
#
#   sbatch sweep.sh                                              # 3 periods x 3 settings x 5 seeds = 45 runs, 1M steps,
#                                                                #   1 GPU + MPS, 23 at once (2 waves)
#   sbatch --cpus-per-task=46 --mem=160G sweep.sh                 # all 45 at once (1 wave)
#   PERIODS="10000" SEEDS=0-4 sbatch sweep.sh                     # one period: 15 runs
#   STEPS=1e7 PERIODS="50000" sbatch --time=12:00:00 sweep.sh     # 10M steps
#   VARYMON="true" STATIONARY=0 sbatch sweep.sh                    # only the varying-cost runs
#   SCALE=default sbatch sweep.sh                                  # buffer 1e6 / every 20 eps instead of scaled
#   MPS=0 sbatch sweep.sh                                          # GPU without MPS (time-sliced, much slower)
#   DEVICE=cpu sbatch --gres=gpu:0 sweep.sh                        # CPU only
#   DRY=1 bash sweep.sh                                            # print the runs, start nothing
#
# Variables (all optional):
#   SEEDS       "0-4" | "0,2,7" | "3"                     default 0-4
#   PERIODS     env steps between reward changes          default "10000 20000 50000"
#   VARYMON     "false true" | "false" | "true"           default "false true"
#   STATIONARY  1 = add the stationary matched control    default 1
#   BASELINE    1 = add stationary, default buffer        default 0
#   STEPS       training env steps per run                default 1e6
#   SCALE       proportional | default                    default proportional
#   BUF_PHASES, UPDATES_PER_PHASE                         default 1, 10 (as in rocky.sh)
#   MAX_PROCS   runs at the same time (others queue)      default = cpus of the job - 1 (one cpu for the MPS daemon)
#   MPS         1 = start CUDA MPS when running on the GPU    default 1 (see the table above)
#   DEVICE      cuda:0 | cpu                              default cuda:0 if a GPU is allocated, else cpu
#   OVERWRITE   1 = replace existing results of the same setting / seed (otherwise such a run refuses to start)
#   EXTRA       extra hydra overrides for every run, e.g. EXTRA="experiment.testing_frequency=1e5"
# Results: same folders as rocky.sh (general_models/.../[nonstationary/period_*/][buf_*_every_*/][steps_<N>/]);
#          runs of other than 1M steps get a steps_<N>/ folder, so they never overwrite the 1M runs
# Logs:    slurm_logs/<jobid>_<stamp>_sweep.out (job, run list, exit codes) and <...>_<tag>_seed<s>.out per run
#SBATCH --job-name=monmdp_sweep
#SBATCH --account=aip-gburlet
#SBATCH --partition=gpubase_bynode_b2
#SBATCH --time=0-11:59
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --output=/scratch/montaser/MonMDP/slurm_logs/%j.out
# memory: ~1-2 GB per run at 1M steps with a scaled buffer, ~4-7 GB at 10M+ steps or with the 1e6 buffer;
#         scale --mem with --cpus-per-task (~4 GB per concurrent run)
# cpus:   1 per concurrent run + 1 for MPS; the GPU had room to spare at 12 runs, so raise --cpus-per-task to run more

SEEDS_ARG=${SEEDS:-0-4}
PERIODS=${PERIODS:-10000 20000 50000}
VARYMON=${VARYMON:-false true}
STATIONARY=${STATIONARY:-1}
BASELINE=${BASELINE:-0}
STEPS=${STEPS:-1e6}
SCALE=${SCALE:-proportional}
BUF_PHASES=${BUF_PHASES:-1}
UPDATES_PER_PHASE=${UPDATES_PER_PHASE:-10}
MAX_PROCS=${MAX_PROCS:-$(( ${SLURM_CPUS_PER_TASK:-5} > 1 ? ${SLURM_CPUS_PER_TASK:-5} - 1 : 1 ))}
EXTRA=${EXTRA:-}
[ "${OVERWRITE:-0}" = 1 ] && EXTRA="$EXTRA +overwrite=true"
EP_LEN=100
REPO=/scratch/montaser/MonMDP
die() { echo "sweep.sh: $*" >&2; exit 1; }

if [ -z "$DEVICE" ]; then
  if [ -n "$CUDA_VISIBLE_DEVICES" ] && [ "$CUDA_VISIBLE_DEVICES" != "NoDevFiles" ]; then DEVICE=cuda:0; else DEVICE=cpu; fi
fi

# ---- seeds
if [[ "$SEEDS_ARG" =~ ^([0-9]+)-([0-9]+)$ ]]; then SEED_LIST=$(seq "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}")
elif [[ "$SEEDS_ARG" =~ ^[0-9]+(,[0-9]+)*$ ]]; then SEED_LIST=${SEEDS_ARG//,/ }
else die "SEEDS must look like 0-4, 0,2,7 or 3; got '$SEEDS_ARG'"; fi
[[ "$SCALE" == proportional || "$SCALE" == default ]] || die "SCALE must be proportional or default, got '$SCALE'"
for v in $VARYMON; do [[ "$v" == true || "$v" == false ]] || die "VARYMON values must be true/false, got '$v'"; done

# ---- buffer / training interval for a period (empty period = default buffer)
scale_args() {  # $1 = period or "" -> prints "<hydra overrides>|<tag suffix>" (period checked by the caller)
  local p=$1
  if [[ "$SCALE" == proportional && -n "$p" ]]; then
    local buf=$(( p * BUF_PHASES )) every=$(( p / EP_LEN / UPDATES_PER_PHASE ))
    echo "experiment.replay_buffer_size=$buf experiment.train_every_episodes=$every|_buf${buf}_every${every}"
  else
    echo "|_defaultbuf"
  fi
}

# ---- the run list: "<tag>|<hydra overrides>"
RUNS=()
for P in $PERIODS; do
  [[ "$P" =~ ^[0-9]+$ ]] || die "PERIODS must be integers, got '$P'"
  [[ "$SCALE" == default ]] || (( P % (EP_LEN * UPDATES_PER_PHASE) == 0 )) \
    || die "period $P must be a multiple of $EP_LEN x UPDATES_PER_PHASE ($UPDATES_PER_PHASE)"
  IFS='|' read -r SARGS SUFFIX <<< "$(scale_args "$P")"
  for V in $VARYMON; do
    RUNS+=("nonstationary_p${P}_varymon${V}${SUFFIX}|+nonstationary=reward_change nonstationary.vary_monitor_cost=$V nonstationary.period_timesteps=$P $SARGS")
  done
  [ "$STATIONARY" = 1 ] && RUNS+=("stationary_matchp${P}${SUFFIX}|$SARGS")
done
if [ "$BASELINE" = 1 ]; then
  RUNS+=("stationary_defaultbuf|experiment.replay_buffer_size=1000000 experiment.train_every_episodes=20")
fi
[ ${#RUNS[@]} -gt 0 ] || die "nothing to run"

# ---- logs (Slurm keeps writing to the renamed job log)
LOG_DIR=$REPO/slurm_logs
STAMP=$(date +%Y-%m-%d_%H-%M-%S)
JOB=${SLURM_JOB_ID:-local}
PREFIX="$LOG_DIR/${JOB}_${STAMP}"
if [ -n "$SLURM_JOB_ID" ] && [ -f "$LOG_DIR/$SLURM_JOB_ID.out" ]; then mv "$LOG_DIR/$SLURM_JOB_ID.out" "${PREFIX}_sweep.out"; fi

N=$(( ${#RUNS[@]} * $(echo $SEED_LIST | wc -w) ))
echo "$(date) $N runs (${#RUNS[@]} settings x seeds $(echo $SEED_LIST)), $STEPS steps, device $DEVICE, up to $MAX_PROCS at once"
for r in "${RUNS[@]}"; do echo "  ${r%%|*}: ${r#*|}"; done

if [ "${DRY:-0}" = 1 ]; then echo "(DRY=1: nothing started)"; exit 0; fi

source /scratch/montaser/miniforge3/bin/activate mmdp
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # one thread per run; parallelism comes from the runs
cd "$REPO"
MPS_STARTED=0
if [[ "$DEVICE" == cuda* ]]; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  # CUDA MPS: lets the runs' kernels execute concurrently instead of time-slicing the GPU between processes.
  # Measured (bench_gpu_share.sh, H200, 12 processes): 13x the throughput of one process with MPS, 1.8x without.
  if [ "${MPS:-1}" = 1 ]; then
    export CUDA_MPS_PIPE_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps_${JOB} CUDA_MPS_LOG_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps_log_${JOB}
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    if nvidia-cuda-mps-control -d; then MPS_STARTED=1; echo "CUDA MPS on"; else echo "CUDA MPS failed to start: runs time-slice the GPU"; fi
  fi
fi
stop_mps() { [ "$MPS_STARTED" = 1 ] && echo quit | nvidia-cuda-mps-control; }
trap stop_mps EXIT

STATUS=$(mktemp)
run_one() {  # $1 tag, $2 seed, $3 overrides; appends "<exit> <tag> seed<s>" to $STATUS
  local tag=$1 seed=$2 args=$3 log="${PREFIX}_${1}_seed${2}.out"
  # shellcheck disable=SC2086  # the overrides are space-separated words on purpose
  python run_plants_env.py $args $EXTRA \
    experiment.rng_seed="$seed" experiment.training_timesteps="$STEPS" \
    agent.critic.device="$DEVICE" agent.critic.reward_model.device="$DEVICE" \
    +agent.critic.reward_model.flatten=True \
    hydra.run.dir="outputs/sweep_${JOB}/${tag}_seed${seed}" \
    > "$log" 2>&1
  local rc=$?
  echo "$rc $tag seed$seed" >> "$STATUS"
  echo "$(date) $([ $rc = 0 ] && echo done || echo "FAILED (exit $rc)") $tag seed$seed"
}

for r in "${RUNS[@]}"; do
  for S in $SEED_LIST; do
    while [ "$(jobs -rp | wc -l)" -ge "$MAX_PROCS" ]; do wait -n; done  # queue when all slots are busy
    run_one "${r%%|*}" "$S" "${r#*|}" &
    sleep 1  # stagger start-up (env construction, CUDA context)
  done
done
wait

FAILED=$(awk '$1 != 0' "$STATUS" | wc -l)
echo "$(date) finished: $(( N - FAILED ))/$N ok"
[ "$FAILED" -eq 0 ] || { echo "failed runs:"; awk '$1 != 0 {print "  " $2 " " $3 " (exit " $1 ")"}' "$STATUS"; }
rm -f "$STATUS"
exit $(( FAILED > 0 ))
