# Workspace layout for the clean rewrite (branch `loop`)

Agreed 2026-11-29. The prototype (branch `loop-prototype`) produced the Burgers results of tiers 1-5 and the
no-drift runs; it is frozen and tagged (`prototype-final`) once those runs are done. The rewrite happens on `loop`:
every file is typed by me from a template / ready code with an explanation per section, then committed by me.
When `loop` reproduces the prototype's Burgers numbers it is merged into `main`.

## Branches

| Branch | Role |
|---|---|
| `loop-prototype` | frozen prototype, tag `prototype-final`; thesis numbers point here. No new features. |
| `loop` | clean rewrite, piece by piece. |
| `main` | only finished and tested code. |

The exploratory checks of `discovery/` (alignment_check, eps_calibration, stage0_* ...) are not ported; they stay in
the prototype history and their conclusions are in the notes.

## Folders

```
symmetry-pinn/
├── symloop/                  the method, one package
│   ├── equations/            the ONLY place that knows which PDE it is
│   │   ├── base.py           Equation: F(u,u_x,u_xx; g,nu), true generators, solver right-hand side
│   │   ├── burgers.py
│   │   ├── reaction_diffusion.py   (Fisher-KPP = same file, other g)
│   │   └── heat.py
│   ├── data.py               solve, sample sparse + noisy points, held-out split
│   ├── model.py              u network, g models (poly / MLP), learnable nu
│   ├── jets.py               derivatives of the network
│   ├── basis.py              30 basis fields, prolongation, columns of A built from the equation's F
│   ├── sym_loss.py           L_sym, column scaling, learnable generator
│   ├── train.py              one training -> its own result folder
│   ├── candidates.py         SVD, cleaning
│   └── loop.py               the loop; acceptance rules are options
├── compare/                  existing methods
│   ├── lienlsd.py            SVD + threshold, no held-out test
│   ├── oracle.py             PINN with the true symmetries given
│   └── sindy.py, gpinn.py    later
├── configs/                  one small JSON per experiment
├── runs/                     shell scripts that run the configs
├── analysis/                 tables and figures; reads results/ only
├── tests/                    maths checks + reproduction test
├── data/      (gitignored)   generated, fixed seeds
├── results/   (gitignored)   results/<experiment>/<run>/ {config.json, metrics.json, model.pt, log}
├── notes/  paper/
```

## Rules

1. **The equation lives in one file.** For u_t = F(u, u_x, u_xx; g, nu) the columns of A come from the prolongation
   applied to F, so `basis.py` never mentions Burgers. A new PDE = its F and its true generators.
2. **One folder per run with its own config.** Folder name = short hash of the config, so two settings never collide
   (no more name tags like `_md180`) and no shared metrics file written by many processes at once.
3. **Tests check the maths for every equation:** known symmetries give A v ~ 0 on an exact solution; the solver matches
   exact solutions (Cole-Hopf, heat kernel); reproduction test: Burgers numbers of the prototype within seed noise.
4. **Analysis only reads files**; every table and figure comes from a script in `analysis/`.
5. Configs are JSON (no new dependency). `pinn/`, `discovery/`, `experiments/` are removed on `loop` once `symloop/`
   replaces them.

## Order of the rewrite

1. `data.py` — solver, sampling, held-out split
2. `model.py`, `jets.py`
3. `equations/base.py`, `burgers.py`
4. `basis.py` + test: known symmetries give A v ~ 0
5. `sym_loss.py`
6. `train.py`
7. `candidates.py`, `loop.py`
8. reproduction test against the prototype -> merge into `main`
9. reaction-diffusion and Fisher-KPP, then heat
10. `compare/`: no-test ablation and oracle, then LieNLSD, then SINDy / gPINN

## Reproduction finding (2026-12-03, checked while reviewing piece 6 `train.py`)

Cubic baseline (N 1000, 0% noise, k 0, poly, seed 0, late hold-out), same machine (torch 2.14.1, 4 threads):

| | nu_hat |
|---|---|
| prototype, stored in `results/oracle/metrics.jsonl` (Nov) | 0.10004222 |
| prototype code rerun today (twice) | 0.10007247, 0.10007247 |
| new `symloop/train.py` (three runs) | 0.10009206 every time |
| new code + prototype residual form + prototype derivative order | 0.10007247 (bit-identical to prototype today) |

- Both codes are deterministic run to run on the same setup.
- The stored November numbers are NOT reproducible bit-for-bit today, even by the prototype itself (different
  torch / environment). So the reproduction test (step 8) compares against the prototype **rerun today**, never
  against stored numbers.
- New vs prototype differ only by floating-point operation order, not by any change in the method:
  (1) residual written u_t - F(...) (one F shared with basis.py) instead of u_t + u u_x - nu u_xx - g, and
  (2) jets.py computes u_t before u_x (the prototype computed u_x first). With both orders switched back the result is
  bit-identical. Rounding differences of 1e-16 grow over 4000 Adam + ~2200 L-BFGS steps to ~1e-2 in c_5,
  much smaller than the seed spread (c_5: 0.38 seed 0 vs 0.21 seed 1).
- Decision: keep the clean code; step 8 checks "within seed spread". A bit-exact check is possible with the
  two orders switched in a scratch copy, if ever needed.

## Piece 8 result: reproduction test passed (2026-12-03, ubuntu, `runs/repro_piece8.sh`)

Same 3 chains with both codes, run side by side today (N 1000, noise 1 %, k 0, poly, clean + learn, rule R <= 1.1 without
drift limit; the paired test is off because the prototype has none). New: `symloop.loop` + `configs/repro_*.json`;
prototype: tag `prototype-final`, `discovery.sym_loop --prep clean --learn --max-drift 180`, in its own worktree with an
empty `results/` (everything retrained today).

| chain | decisions (pass.candidate) | accepted | nu err new / proto | final c (new / proto) |
|---|---|---|---|---|
| cubic | identical: 1.1 acc, 1.2-1.3 dup after training, 1.4-1.5 R, 2.1-2.2 R | scaling (both) | 0.17 % / 0.14 % | c3 -1.0017 / -1.0034 |
| g0 | identical: 1.1-1.3 acc, 1.4 dup, 1.5 R, 2.1 R, 2.2 dup, 2.3 R | 3 = Galilean, scaling, projective (both) | 0.14 % / 0.13 % | all ~ 1e-4 (both) |
| cubic_e01 | identical: 1.1-1.2 R | nothing (both) | 0.39 % / 0.40 % | baseline |

- R of every candidate agrees to ~1 % (e.g. cubic 1.1: 0.951 / 0.951), except candidates that collapse nu_hat -> 0
  (R ~ 600-1300 in both; rejected either way).
- Candidate vectors: start vectors 0.01-6 deg apart, accepted final vectors <= 5 deg apart; larger angles only in the
  collapsed, rejected runs.
- Baselines: cubic nu_hat 0.10038 / 0.10028, c5 0.332 / 0.339 (seed spread of c5: 0.38 vs 0.21).
- Same chains with the default rule (paired test on), new code, Mac, cubic: same decisions, scaling accepted, the
  paired test never disagrees with R here (false candidates p < 1e-20, accepted ones p > 0.9).
- Logging differences only: the prototype's per-candidate `res` is for the start vector (`res_final` for the trained one),
  the new `res` is for the trained vector; the prototype result also has `err_g`.
- Data files: `data/*.npz` (written 2026-12-01) differ from what both the prototype-equivalent and the new `data.py`
  produce today by <= 6.7e-16 (x, t, exp_id identical). Irrelevant for runs (they read the stored files), but
  regenerating `data/` changes the data at that level.
- Decision: the new code reproduces the prototype within run-to-run noise -> `loop` can be merged into `main`.
