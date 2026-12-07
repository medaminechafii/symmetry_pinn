# Final experiments (plan, 2026-12-08; APPROVED by the user 2026-12-08: poly main arm + MLP0 subset)

Frozen code (code freeze 2026-12-07): symloop/ with the refit acceptance rule (LoopConfig defaults: test "refit",
refit_iter 2000, mu 1, clean + learn, max 2 passes / 5 candidates / 2 rejections, base seeds 0 and 1).
Comparison ports validated on the authors' own examples (notes/compare_methods.md: PINN-SR 2026-12-07,
DeePyMoD 2026-12-08, LieNLSD earlier). Every earlier result (pilots, old held-out rule) is development material;
the paper reports only the runs below. Replication unit: experiment k = 0, 1, 2 of each data set (own initial condition, observation points
and noise; data.N_EXP = 3, so 3 is the maximum without code changes).

## Questions the runs must answer
Q1 Does the loop find the true symmetries and does the law improve (rhs_err, nu error, err_g vs baseline, vs oracle)?
Q2 Does it refuse false ones (near-symmetric eps data and data without a symmetry in the basis)?
Q3 How does this depend on the amount / quality of data (N, noise, scattered vs sensors)?
Q4 How does it compare with PINN-SR, DeePyMoD, LieNLSD given the same data (and the same knowledge where possible)?

## Block A -- Burgers grid (Q1-Q3), loop + oracle
sources g0, cubic (true symmetries) and cubic_e01, cubic_e003 (eps controls)
x N 1000, 200 x noise 1 %, 10 % x layout scattered, sensors x k 0, 1, 2   -> 96 chains, arm poly
oracle (true generators given) on g0 and cubic                              -> 48 oracle runs (reuse the baselines)
Estimate: ~1 h per chain on one thread -> ~12-14 h on the 8 ubuntu cores.

## Block MLP -- no polynomial assumption (Q1, Q4), arm MLP0 (g_hat = net(u), free constant)
flagship cases cubic, g0, burgers_const, rd_cubic, cubic_e01 x N 1000, scattered x noise 1 %, 10 % x k 0, 1, 2
-> 30 chains + oracles (MLP0), and UPINN on the same 30 data sets (its F(u) network is the same prior as MLP0).
Shows that the loop works without assuming a polynomial g and compares directly with UPINN and the MLP0 baseline.

## Block B -- other equations (Q1, Q2), loop + oracle, N 1000, noise 1 %, scattered, k 0, 1, 2
true symmetries: rd_cubic, rd_u2, rd_u5, rd_exp (poly0), burgers_const (poly0), rd_lin, heat
controls (no / only near symmetry in the basis): rd_cubic_e01, fisher, burgers_u2, burgers_lin
-> 33 chains (~5 h on 8 cores) + oracles where true symmetries exist.
KdV: kdv_g0, kdv_const (poly0), kdv_cubic x k 0, 1, 2 -> 9 chains, ~6-8 h each with 2 threads -> ~16 h.

## Block C -- comparison (Q4), Burgers g0 and cubic, N 1000, noise 1 % and 10 %, scattered and sensors, k 0, 1, 2
24 data sets, each with:
- PINN-SR known backbone (same knowledge as ours), ~3.5 h each        -> ~84 core-h (~11 h on 8 cores)
- DeePyMoD known operator and whole right-hand side (their logic)     -> minutes each
- LieNLSD (symmetry discovery only; reports which generators it finds) -> minutes each
- PINN-SR as published (full 16-term library), k 0 only (8 data sets, ~8 h each) -> ~64 core-h
- UPINN: in Block MLP (same prior as MLP0), not here
Our loop, baseline and oracle on these 24 data sets come from Block A (same data, nothing re-run).

## Split over two machines, ~24 h each (estimates: python3 runs/final.py hours A B C mlp kdv)
14-core machine: blocks A + B + C (~333 core-h)     bash runs/final.sh 14 A B C
ubuntu, 8 cores: blocks mlp + kdv (~189 core-h)      bash runs/final.sh 8 mlp kdv
Each machine runs its blocks as one queue, longest jobs first, one thread per job (KdV too; the pilot used 2).
Blocks write to separate experiment folders and share no cached trainings, so the split changes no result;
copy results/final_*/ to one machine for the analysis.
Runner: runs/final.py (job lists, data, one job) + runs/final.sh <parallel> <blocks>; results/final_<block>/,
logs/final_<block>/<job>.log with wall times;
one analysis script per block (tables for the paper; ground truth = rhs_err on the dense exact solution,
decision correctness = accepted candidate's nearest true generator, as in the pilots).

## Left out (future work in the paper)
Real data (scratch assay; needs code changes), MLP0 outside the flagship cases, N 50, more than 3 draws (N_EXP = 3), k-fold CV,
generator snapping, other acceptance rules.
