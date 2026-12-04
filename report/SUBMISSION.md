# Submission checklist (Fri 4 Dec 2026)

Checked against the project handout ("Super Mario RL Project") and the v1.1 announcement.

## What we hand in

| Deliverable | Handout requirement | Status |
|---|---|---|
| **Report** | Max 8 pages, one per group, with the 9 required sections | `report/REPORT.pdf`: 8 pages, sections 1–9 in the handout's order. Rebuild with `python report/build_report.py`, then re-export the PDF (see the top of that script). |
| **Code link** | A link to the code repo, with a README that reproduces the results | The link is at the top of the report. **The repo is private**: make it public or give the TAs access before submitting. |
| **Presentation** | Suggested order: paper idea → Mario's challenges → baseline vs. method → claims vs. results → variations → final results | `slides/HL-Gauss_on_Super_Mario.pdf`, 16 slides in that order. Presenters are listed in `slides/README.md`. |
| **TA interview** | About 20 min per group, before the presentation; each student explains the part they developed, using a fixed question template | Everyone: re-read your own code and your report section (see below). |

The handout does not ask for a trained checkpoint. Upload one only if the course page asks for it.

## Required report sections

| # | Section | Where it comes from |
|---|---|---|
| 1 | Paper summary | `fares_sections.md` |
| 2 | Why this paper for Mario | `fares_sections.md` |
| 3 | Implementation | `fares_sections.md` |
| 4 | Results vs. baseline: same budget and metric, learning curves over ≥ 3 seeds | `marwan_sections.md` (baseline), `alqaseem_sections.md` (protocol, results) |
| 5 | Ablation | `abdulaziz_sections.md` |
| 6 | Claims vs. reality | `alqaseem_sections.md` |
| 7 | Design variations, each "we changed X because we observed Y" | `almothana_sections.md`, `fares_sections.md` |
| 8 | Contribution statement | `contributions.md` |
| 9 | Limitations and conclusions | `alqaseem_sections.md` |

## Rules we checked

- **One paper, 2022 or later, allowed venue:** Farebrother et al., ICML 2024.
- **Core contribution, not one trick:** the full HL-Gauss classification value function.
- **Single approach only:** nothing abandoned is presented.
- **Variations from the same paper, each with a reason:** two-hot ablation (paper's key component removed),
  σ/ς (a hyperparameter the paper studies), value range and bins (adapting to Mario), Q ≈ 0 initialisation.
- **Evaluation:** the same environment and step budget (2M) for every run. Metric: x-distance and completion on a
  held-out stage (2-1, never reached in training).
- **Emulator v1.1:** the wheels in `wheels/` are byte-identical to `CS224_Final_Project_v1.1.zip`, and that
  version is installed. Every run used it.

## Before the interview, each of us

- **Fares:** `hlgauss_ddqn.py` (network, update, target clipping, `init_q`), `train_hlgauss.py`.
- **Marwan:** `train_baseline.py`, the compute benchmark, why both start from scratch.
- **Abdulaziz:** `hl_gauss.py`, both projections and their tests; read `abdulaziz_sections.md` (a stand-in).
- **Almothana:** `measure_returns.py`, the value range, the σ runs; read `almothana_sections.md` (a stand-in).
- **Alqaseem:** `eval_heldout.py`, `plot_report.py`, the held-out protocol.

The Q&A in the presentation focuses on the paper and its theory. Everyone should be able to explain HL-Gauss vs.
two-hot, why cross-entropy is scale-invariant, and the claims C1, C2 and C4.

## Still open

- [ ] The baseline's held-out 2-1 numbers (slide 15, §4.3 and §7.2). The baseline replication is running; Marwan's
  checkpoints work too.
- [x] The Q ≈ 0 variation results (§7.2, slide 14).
- [ ] Repo access for the TAs.
- [ ] Optional: owners replace the stand-in sections and slides with their own.
