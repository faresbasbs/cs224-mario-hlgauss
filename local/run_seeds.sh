#!/bin/bash
# Run several seeds in parallel on one machine with a GPU (e.g. WSL2 on a desktop), the local equivalent of
# `sbatch --array=... ibex/train_hlgauss.sbatch`. Extra arguments go straight to train_hlgauss.py:
#
#     bash local/run_seeds.sh "0 1 2" --steps 1000000 --v-min -60 --v-max 660                   # full method
#     bash local/run_seeds.sh "0 1 2" --projection two_hot --steps 1000000 --v-min -60 --v-max 660   # ablation
#
# Each seed runs in the background and logs to local/logs/<name>_seed<N>.log. The script returns at once;
# follow progress with `tail -f local/logs/*.log` and check running jobs with `pgrep -af train_hlgauss`.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

SEEDS="$1"; shift
NAME="hl_gauss"
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    case "${args[$i]}" in
        --name) NAME="${args[$((i + 1))]}" ;;
        --projection) [[ " ${args[*]} " == *" --name "* ]] || NAME="${args[$((i + 1))]}" ;;
    esac
done

# Each run's emulator and PyTorch would otherwise use every core; split the cores between parallel runs.
N_SEEDS=$(wc -w <<< "$SEEDS")
export OMP_NUM_THREADS=$(( $(nproc) / N_SEEDS > 1 ? $(nproc) / N_SEEDS : 1 ))
COMMIT=$(git rev-parse --short HEAD)
git diff --quiet HEAD -- '*.py' || echo "WARNING: uncommitted .py changes; runs are not reproducible from $COMMIT."
mkdir -p local/logs

for SEED in $SEEDS; do
    LOG="local/logs/${NAME}_seed${SEED}.log"
    echo "commit=$COMMIT seed=$SEED threads=$OMP_NUM_THREADS args=$* started=$(date -Is)" > "$LOG"
    nohup python train_hlgauss.py --seed "$SEED" "$@" >> "$LOG" 2>&1 &
    echo "started seed $SEED (pid $!) -> $LOG"
done
