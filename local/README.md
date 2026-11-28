# Running on a local GPU (Windows + WSL2)

This is an alternative to Ibex when your Windows PC has an NVIDIA GPU. The course's `nes-py` emulator runs
inside WSL2 (Ubuntu) using the Linux wheel in `wheels/`, and PyTorch uses the GPU through the Windows
NVIDIA driver.

## One-time setup

1. **In PowerShell, as yourself:**
   ```powershell
   wsl --install -d Ubuntu-24.04
   ```
   Approve the admin prompt, **restart Windows**, then open "Ubuntu" from the Start menu and create a Linux
   username and password.
2. **In Ubuntu:** clone the repo into the Linux filesystem, which is much faster than `/mnt/c`. Pulling from
   your Windows checkout needs no GitHub login:
   ```sh
   sudo apt-get update && sudo apt-get install -y git curl
   git clone /mnt/c/Users/<you>/Documents/cs224-mario-hlgauss ~/cs224-mario-hlgauss
   cd ~/cs224-mario-hlgauss
   nvidia-smi              # should list your GPU
   bash ibex/setup.sh      # same setup as on Ibex: .venv + CUDA torch + sanity checks
   ```
3. **Smoke test** (the same as `ibex/smoke.sbatch`, without Slurm):
   ```sh
   bash ibex/smoke.sbatch
   ```

## Runs

```sh
bash local/run_seeds.sh "0 1 2" --steps <BUDGET> --v-min <VMIN> --v-max <VMAX>
tail -f local/logs/*.log
```

- Seeds run in parallel, and the CPU cores are split between them.
- Results go to `runs/<name>_seed<N>/`.

To update the code later: commit on Windows, then run `git pull` in `~/cs224-mario-hlgauss`.

## Fair comparisons

Wall-clock speed differs between machines, but steps don't. Every comparison is at the **same step budget**.
Still, run the baseline, the method and the ablation on the same kind of machine when possible, and record
which machine each run used (the log header records the commit).
