#!/bin/bash
# Short end-to-end check on a GPU before launching real runs:
# - trains 20k steps with the two-hot placeholder (works before hl_gauss.py is merged)
# - reports steps/second, so Marwan can size the budget
# - plays one evaluation game with verify.py on the final checkpoint
#
#     sbatch ibex/smoke.sbatch
#
#SBATCH --job-name=mario-smoke
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=ibex/logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source .venv/bin/activate

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

STEPS=20000
start=$(date +%s)
python train_hlgauss.py --seed 0 --projection two_hot --steps "$STEPS" --name smoke
elapsed=$(( $(date +%s) - start ))
echo "SMOKE_TRAIN_OK steps=$STEPS seconds=$elapsed steps_per_second=$(( STEPS / (elapsed > 0 ? elapsed : 1) ))"
echo "Estimated hours for 1M steps: $(python -c "print(round(1_000_000 / ($STEPS / max($elapsed, 1)) / 3600, 1))")"

python verify.py runs/smoke_seed0/final.pt
echo "SMOKE_OK"
