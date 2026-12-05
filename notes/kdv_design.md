# KdV extension: design (2026-12-05, proposal, nothing implemented)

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
