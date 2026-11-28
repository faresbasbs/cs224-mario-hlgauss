#!/bin/bash
# Train the HL-Gauss method: one array task per seed. Extra arguments go straight to train_hlgauss.py, so the
# same script runs the full method, the ablation and the variations, all with the same resources:
#
#     sbatch --array=0-2 ibex/train_hlgauss.sbatch                                    # full method, seeds 0-2
#     sbatch --array=0-2 ibex/train_hlgauss.sbatch --projection two_hot               # ablation (Abdulaziz)
#     sbatch --array=0-2 ibex/train_hlgauss.sbatch --sigma-ratio 0.25 --name sigma025 # variation (Almothana)
#
# The step budget and value range are passed explicitly once frozen, e.g. --steps 1000000 --v-min -60 --v-max 660.
# Set --time from the smoke job's "Estimated hours" line plus margin; the value below is a guess.
#
#SBATCH --job-name=mario-hlgauss
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=ibex/logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source .venv/bin/activate

SEED="${SLURM_ARRAY_TASK_ID:-0}"
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} seed=$SEED commit=$(git rev-parse --short HEAD) args=$*"
if ! git diff --quiet HEAD -- '*.py'; then
    echo "WARNING: uncommitted changes to .py files; this run is not reproducible from the commit above."
fi
nvidia-smi --query-gpu=name --format=csv,noheader || true

python train_hlgauss.py --seed "$SEED" "$@"
echo "TRAIN_OK seed=$SEED"
