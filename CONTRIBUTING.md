# How we work

## The one rule

**Nobody pushes to `main`.** Every change goes through a pull request, and a PR is merged only after
**at least one other team member has reviewed and approved it**.

Your own approval doesn't count. If a reviewer requests changes, fix them and ask again.

## Workflow

1. **Update `main`.**
   ```sh
   git checkout main
   git pull
   ```
2. **Create a branch named `<yourname>/<topic>`**, for example `fares/categorical-head`,
   `abdulaziz/hl-gauss-projection` or `almothana/value-range`.
   ```sh
   git checkout -b fares/categorical-head
   ```
3. **Commit small and often, and push your branch.**
   ```sh
   git push -u origin fares/categorical-head
   ```
4. **Open a PR into `main`.**
   ```sh
   gh pr create
   ```
   Fill in the template and request a reviewer.
5. **The reviewer reads the code, runs the sanity checks, then approves or requests changes.**
6. **After approval, the PR author merges** with "Squash and merge" and deletes the branch.

## Who reviews what

Pick the teammate whose part your change touches. If it touches nobody else's part, pick anyone.

| Change | Suggested reviewer |
|---|---|
| Core method (`hlgauss_ddqn.py`), owned by Fares | Abdulaziz |
| Projection component (`hl_gauss.py`), owned by Abdulaziz | Fares |
| Baseline, repo, README, owned by Marwan | Alqaseem |
| Environment / variation, owned by Almothana | Fares |
| Evaluation / plots, owned by Alqaseem | Marwan |

Reviewing is also interview prep: the TA interview asks each of us to explain our part, and reviewing helps
you understand how the parts connect.

## Rules for shared things

- **`CONTRACT.md` is frozen.** Changing an interface or a shared setting (value range, budget, seeds, levels,
  shared hyperparameters) needs a PR that the affected owners approve, plus a message in Discord.
- **Every change of method needs a reason**, written in the PR as "we changed X because we observed Y". The
  report needs these.
- **Never tune on the held-out level.** Select checkpoints on the validation level only.
- **Don't commit large files.** Training runs (`runs/`), checkpoints and logs stay out of git; share result
  CSVs and figures through a PR into `results/`.
- **Before asking for review, run the sanity checks:**
  ```sh
  python ddqn.py
  python hlgauss_ddqn.py
  ```
