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
