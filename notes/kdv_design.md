# KdV extension: design (2026-12-05) and pilot results (2026-12-06)

## Equation and data sets
u_t = -u u_x - delta u_xxx + g(u),  x in [0, 2pi) periodic, t in [0, 2], delta = 0.02 (unknown, learned like nu).
Exact Lie point symmetries in our 30-field quadratic library (standalone sympy check with the substituted criterion,
scratchpad kdv_sym.py, delta = 1/50; the g = 0 result reproduces the textbook KdV algebra):
| g | dim | symmetries |
|---|---|---|
| 0 (KdV) | 4 | d/dx, d/dt, Galilean t d/dx + d/du, scaling x d/dx + 3t d/dt - 2u d/du |
| 0.5 (constant) | 4 | d/dx, d/dt, Galilean, deformed scaling x d/dx + (5/4) t^2 d/dx + 3t d/dt + ((5/2) t - 2u) d/du |
| -u^3, -u^2, -u, -u^3 + 0.1u, u - u^2 | 2 | translations only |
- Scaling needs g homogeneous of degree 5/2 (u ~ lam^-2, t ~ lam^3): no polynomial g keeps it, unlike Burgers (u^3).
- Proposed data sets: kdv_g0 (main: Galilean + scaling, like Burgers g0), kdv_const (poly0 arm: deformed scaling,
  like burgers_const), kdv_cubic (control: the loop must accept nothing).
- KdV has no damping: u does not decay, so the late held-out window keeps its signal (unlike our decaying data).

## Solver check (scratchpad kdv_solve.py, our random IC, T = 2)
Spectral in x + RK4 with the step from the dispersion stiffness (delta k_max^3, half the RK4 limit on the imaginary axis):
| delta | steps | time | mass drift | energy (mean u^2) drift | max|u| (start 0.77) | spectrum tail |
|---|---|---|---|---|---|---|
| 0.01 | 30 k | 1.7 s | 3e-16 | 1e-15 | 0.96 | 8e-11 |
| 0.02 | 60 k | 3.2 s | 2e-16 | 0 | 0.84 | 7e-15 |
| 0.05 | 150 k | 7.8 s | 8e-16 | 5e-15 | 0.66 | 5e-15 |
No dealiasing needed (same results with 2/3 dealiasing). delta = 0.02: steepening, amplitude grows (soliton formation).

## Code changes needed (third-order equation)
1. equations/base.py + all equations: F needs u_xxx. Proposal: keyword argument F(x, t, u, u_x, u_xx, g, nu, u_xxx=0)
   (Burgers / RD unchanged), plus a class attribute `order` (2 or 3) and the true coefficient `nu_true`
   (0.1 Burgers/RD, 0.02 KdV) instead of the global data.NU in the solver and in evaluate.py.
2. basis.py: the prolongation is written up to phi^xx; generalise to phi^{x^k} up to eq.order (phi^xxx for KdV) and the
   substitution u_{x^k t} -> D_x^k F, which needs jets up to u_xxxxx for KdV (order + 2).
3. jets.py: order up to 5 (autograd, cost grows with order).
4. data.py: rhs passes u_xxx; n_steps from the equation's stiffness (nu k^2 for order 2, delta k^3 for KdV).
5. equations/kdv.py: F = -u u_x - nu u_xxx + g; GENERATORS d/dx, d/dt, Galilean, scaling, scaling_const; TRUE table.
6. train.py: the PDE loss needs jets up to eq.order (3); the symmetry loss up to eq.order + 2.
Checks: basis vs the standalone sympy result (same null spaces); solver conservation; prolongation on exact data.

## Pilot results (ubuntu, runs/kdv_pilot.sh, finished 2026-12-06; copied to results/kdv_pilot/, logs results/kdv_pilot_logs/)
N 1000, noise 1 %, scattered, k 0, held-out late, default rule (R <= 1.1 and paired test, no drift limit); each job = loop
chain then oracle, 3 jobs in parallel with OMP 2. Wall time: kdv_g0 8.5 h, kdv_const 8.0 h, kdv_cubic 6.3 h.
Metrics from compare/evaluate.py (loop = the chain's final model). For the Mac evaluation the dense files of kdv_const /
kdv_cubic and their sparse N1000 s1 files were regenerated here (deterministic, same as on the ubuntu).
| chain | true non-trivial | loop accepted | distance of the true generators to the final span | rhs_err base / loop / oracle | g_err base / loop / oracle | delta err % base / loop / oracle |
|---|---|---|---|---|---|---|
| kdv_g0 poly | Galilean, scaling | 3 (pass 1: 2, pass 2: 1) | Galilean 0.002, scaling 0.001 | 0.018 / 0.0010 / 0.0011 | 8.2e-3 / 4.6e-4 / 1.3e-4 | 0.048 / 0.007 / 0.072 |
| kdv_const poly0 | Galilean, scaling_const | 2 | Galilean 0.013, scaling_const 0.009 (plain scaling 0.87) | 0.058 / 0.0017 / 0.0017 | 4.5e-2 / 8.7e-4 / 1.2e-4 | 0.19 / 0.15 / 0.19 |
| kdv_cubic poly (control) | none | 1: the KdV scaling x d/dx + 3t d/dt - 2u d/du (distance 0.0004) | - | 0.023 / 0.034 / 0.023 (oracle = baseline) | 7.4e-3 / 1.1e-2 / - | 0.22 / 0.07 / - |
- kdv_g0, kdv_const: both true symmetries found (the deformed scaling too, and the plain scaling correctly not in the
  span); loop = oracle on rhs_err (0.0010 vs 0.0011; 0.0017 vs 0.0017), 17x and 34x better than the baselines.
- The KdV baselines identify g poorly: kdv_g0 baseline g_hat c = 0.03, 0.10, -0.25, -0.29, 0.46 (true 0); kdv_const
  c0 0.505 but c2..c5 up to 0.14. Burgers g0 baseline rhs_err was 0.0067, KdV g0 0.018.
- kdv_const: every candidate trained with a true symmetry has R ~ 0.23-0.32 (held-out error 4x lower than the
  baseline): the baseline extrapolates badly to t > 1.5; the symmetries fix it. Pass 2 found only duplicates.
- kdv_cubic, FALSE ACCEPTANCE: candidate 1.1 = the KdV scaling, accepted with R 0.963, paired p 0.71 (and R_clean 0.929:
  closer to the clean solution in the late window too). The final model is WORSE as an equation (rhs_err 0.023 -> 0.034,
  g_err 7.4e-3 -> 1.1e-2; g_hat -0.91 u^3 + 0.35 u^5 + ...), although delta_hat improved (0.22 -> 0.07 %).
  Three more candidates near the scaling (1.3, 2.1, 2.4: R 0.89-1.02) were rejected only as duplicates; 1.4 (R 1.116) by R.
- Why: no polynomial g can satisfy the scaling (needs g homogeneous of degree 5/2; for g = -u^3 the violation
  -2u g' + 5g = -u^3 is 22 % of RMS(u_t)). So the symmetry loss is NOT driven to 0: final L_sym of the kdv_cubic scaling
  runs 2.8e-5 - 3.3e-5, against 1e-8 - 3e-7 for the true-symmetry runs of kdv_g0 / kdv_const (100-1000x). The penalty
  (mu = 1) acts as a soft regulariser on a poorly identified g_hat (baseline c4 -0.41, c5 -0.48) and the held-out test,
  which sees only u, cannot tell. Same family as the bias-variance effect of design notes 15.7 (N 50).
- Offline check over all chains with a poly arm (no new training; candidate runs matched to log entries by g_hat
  coefficients; scratchpad symfinal.py): accepted candidates that are true symmetries (or combinations of them) all end
  with L_sym <= ~5e-7; the kdv_cubic scaling runs 2.8e-5 - 3.3e-5; candidates rejected by R mostly 1e-6 - 1e-2.
  The 10 %-noise false acceptances (design 15.3 / compare_methods) are NOT separated (2.6e-8 - 3e-6): they are exact
  symmetries of the wrong model g_hat ~ 0, so their loss can go to 0.
- Proposal (not tested, needs OK): an extra acceptance condition "the trained candidate satisfies its symmetry", e.g.
  final L_sym below a fraction of the candidate's starting s^2/n (kdv_cubic 1.1: 3.2e-5 vs 5.0e-4 -> 0.06; kdv_g0 1.1:
  3.7e-8 vs 1.6e-4 -> 2e-4). Would catch kdv_cubic (and symmetries a g model cannot represent), not the noise failures.
