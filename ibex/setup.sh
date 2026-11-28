#!/bin/bash
# One-time environment setup on Ibex. Run it on a login node, from the repo root:
#     bash ibex/setup.sh
# It creates .venv/ with the course's pinned versions (README "Setup") and the CUDA 12.6 build of PyTorch.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
    echo "uv not found: installing it into ~/.local/bin (official installer)."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python --find-links wheels \
    "nes-py==9.0.1+cs224f26.4" "gym-super-mario-bros==9.1.0" "gymnasium==1.4.0" "numpy==2.3.5" pillow
uv pip install --python .venv/bin/python "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu126

# Checks that need no GPU. The emulator check (mario_env.py) runs here too.
.venv/bin/python mario_env.py
.venv/bin/python ddqn.py
.venv/bin/python hlgauss_ddqn.py
echo "SETUP_OK. Next: sbatch ibex/smoke.sbatch"
