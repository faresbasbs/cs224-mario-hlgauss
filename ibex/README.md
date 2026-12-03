# Running on Ibex

Mario training needs the course emulator (`nes-py`), and a GPU helps. Use these scripts on KAUST Ibex
(Slurm). Run every command from the repo root.

> These scripts haven't been run on Ibex yet. If a `#SBATCH` option is rejected (for example `--gpus`), check
> the Ibex docs; older setups use `--gres=gpu:1` instead.

## 0. Log in to the GPU login node

GPU jobs must be submitted from **glogin** (`ilogin` is for CPU-only jobs). Use your KAUST username and
password. Windows 10/11 PowerShell already has `ssh`.

```sh
ssh YOUR_KAUST_USERNAME@glogin.ibex.kaust.edu.sa
```

The private repo needs a key that GitHub accepts (once). On Ibex, run the commands below, then add the printed
line on GitHub under Settings → SSH and GPG keys:

```sh
ssh-keygen -t ed25519 -C "ibex"
cat ~/.ssh/id_ed25519.pub
```

## 1. One-time setup (login node)

`setup.sh` only installs prebuilt packages and runs quick CPU checks, which is fine on a login node. Don't
train on login nodes; always go through `sbatch`.

```sh
git clone git@github.com:faresbasbs/cs224-mario-hlgauss.git
cd cs224-mario-hlgauss
bash ibex/setup.sh
```

The script:
1. installs `uv` if it's missing
2. creates `.venv/` with the course's pinned packages and the CUDA build of PyTorch
3. runs the sanity checks (`mario_env.py`, `ddqn.py`, `hlgauss_ddqn.py`)

It ends with `SETUP_OK`.

## 2. Smoke test (about 1 hour max)

```sh
sbatch ibex/smoke.sbatch
squeue --me                          # job state
tail -f ibex/logs/mario-smoke-<jobid>.out
```

It trains 20k steps with the two-hot placeholder, prints **steps/second and estimated hours per 1M steps**,
then plays one game with `verify.py`. Send the estimate to Marwan for the budget.

## 3. Real runs: one array task per seed

```sh
# Full method, seeds 0-2 (Fares)
sbatch --array=0-2 ibex/train_hlgauss.sbatch --steps <BUDGET> --v-min <VMIN> --v-max <VMAX>

# Ablation, two-hot (Abdulaziz)
sbatch --array=0-2 ibex/train_hlgauss.sbatch --projection two_hot --steps <BUDGET> --v-min <VMIN> --v-max <VMAX>

# Variation, e.g. sigma ratio 0.25 (Almothana)
sbatch --array=0-2 ibex/train_hlgauss.sbatch --sigma-ratio 0.25 --name sigma025 --steps <BUDGET> --v-min <VMIN> --v-max <VMAX>
```

Use the frozen values from `CONTRACT.md` §3 for `<BUDGET>`, `<VMIN>` and `<VMAX>`, and **always pass them
explicitly**, so every run's log shows exactly what it used. Before launching, set `--time` in
`train_hlgauss.sbatch` to the smoke estimate plus about 30%.

Outputs:
- `runs/<name>_seed<N>/`: `train_metrics.csv`, `eval.csv`, checkpoints
- Slurm log: `ibex/logs/mario-hlgauss-<jobid>_<N>.out`, which records the git commit and arguments at the top

## Rules

- **Run from a clean commit on `main`.** The job prints a warning if `.py` files have uncommitted changes.
  Results from such a run can't be reproduced from the commit.
- **Keep the same resources** (one GPU, 4 CPUs) for the baseline, method, ablation and variations, so the
  wall-clock numbers are comparable.
- **Never evaluate on the held-out level while choosing checkpoints.** Use the validation level (Alqaseem's
  protocol).
- `runs/` and `ibex/logs/*.out` are git-ignored. Share results by opening a PR into `results/` with the CSVs and
  figures.
