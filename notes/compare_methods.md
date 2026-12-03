# Methods to compare with (piece 10, `compare/`): what the papers and repos say (read 2026-12-03)

Sources: PDFs in ~/Downloads (UPINN, PINN-SR, SPINN, Tartakovsky 2020); repos read through a fetch agent
(PINN-SR: github.com/isds-neu/EQDiscovery; LieNLSD: github.com/hulx2002/LieNLSD + arXiv 2510.01855 HTML, partly
summarised by the fetch tool). Items marked (unverified) were not read verbatim.

## UPINN (Podina, Eastman, Kohandel, ICML 2023)
- du/dt = N_K[u] + F[u]: N_K known, F unknown -> network F(.; theta_F) next to U(x, t; theta_U) (and B for unknown BCs).
- Loss L = L_M (data MSE) + L_B (boundary) + L_P (mean (N_K[U] + F(U) - U_t)^2), all weights 1 (Sec. 3).
- Burgers test: N_K = nu u_xx, hidden term -u u_x; F gets inputs (u, u_x, u_t) ("inductive prior"); U and F: 8 hidden
  layers x 20, sigmoid, input scaling layer; n_P = 1e4, n_B = 1e2 Latin hypercube; data = noisy IC + one later time.
- Afterwards: symbolic regression (AI Feynman) on the learned F.
- NOT in the paper: optimizer, learning rate, iterations, AI Feynman settings. No official code found (PMLR page has no
  link; GitHub search from a fetch found nothing, not conclusive).
- In our setting: F = g(u) is exactly our MLP baseline (+ symbolic regression of g_hat).

## PINN-SR (Chen, Liu, Sun, Nature Comm. 2021) -- repo Examples/.../Burgers/BurgersEq_UniformSetting.py
- u_t = Phi(u) Lambda, Phi = library, Lambda sparse. Loss = log(L_data + alpha L_phys + gamma ||Lambda||_1).
- Burgers code: net 8 x 20 tanh, inputs scaled to [-1, 1], Xavier init; library 16 terms
  [1, u, u^2, u^3] x [1, u_x, u_xx, u_xxx] (autograd); Lambda init 0.
- Pretraining: L-BFGS-B only (maxiter 10000, maxcor 50, maxls 50, ftol eps) on net + Lambda, alpha 1, gamma 1e-7.
- ADO: 6 iterations of [STRidge on Lambda, then 1000 Adam steps (lr 1e-3, beta1 0.99, beta2 0.9) on the net only,
  Lambda fixed, alpha 2], then a final STRidge. No post-training in this script.
- STRidge: columns L2-normalised; ridge 1e-5; 10 thresholding passes then unregularised refit; tolerance sweep
  (d_tol 1, maxit 100; accept -> tol += d_tol, else tol = max(0, tol - 2 d_tol), d_tol /= 1.618) scored on an 80/20
  split of the collocation rows with err = MSE + l0 * nnz, l0 = held-out MSE of the first call.
- Data: 10 sensors x all time steps, noise 10 % of std(u), N_f = 50000 LHS collocation.
- The source-term example (Discussion/Burgers_Source.py) differs: 29 terms (no constant, + trig terms), Adam 15000 +
  L-BFGS 50000 pretraining, 20 ADO iterations with Adam + L-BFGS, other STRidge settings.
- In our setting: the 16-term library already contains 1, u, u^2, u^3, so cubic / g0 / eps data are inside it;
  u^5, e^u are not.

## LieNLSD (Hu, Li, Lin, ICML 2025; arXiv 2510.01855)
- F is LEARNED: network f(u, u_x, u_xx) -> u_t (200 x 3, sigmoid), trained on derivatives from FINITE DIFFERENCES on a
  dense periodic grid (central differences in x and t). Noise-free data, 10 random ICs.
- Library Theta = all monomials of (t, x, u) up to degree 2 (same 30 coefficients as ours, other order).
- C_i = J_F Theta_n (Jacobian of the net times prolonged library, criterion NOT substituted); C^T C summed over
  100 random points; d = number of singular values (sqrt of eig(C^T C)) below an ABSOLUTE threshold
  (README: Burgers 0.2, heat 0.1; the paper text says 0.5 for Burgers -- unresolved). No column normalisation.
- Sparsification: min ||Q R||_1 with R^T R = I, solved by LADMAP (code constants in utils.py).
- Their "Burgers" is the potential form u_t = u_xx + u_x^2.
- In our setting: no grid, sparse noisy points -> finite differences impossible; needs an adaptation (decision below).

## Tartakovsky et al. 2020 (Water Resources Research)
- Unknown constitutive function K(u) of the STATE learned as a DNN (tanh) inside the PDE, trained on u measurements
  only (data + PDE residual + BC losses). Section 4: nonlinear diffusion div(K(u) grad u) = 0.
- In our setting this IS our MLP baseline (g_hat(u) = DNN inside the residual). It is the reference for the baseline,
  not a separate code; every loop chain already reports baseline vs loop (nu_err_base, c_base).

## SPINN (Zhang et al., J. Comput. Phys. 2023)
- Adds the invariant surface condition eta - tau u_t - xi u_x = 0 of KNOWN symmetries to the PINN loss.
- The ISC holds only for solutions INVARIANT under the symmetry (e.g. travelling waves for d/dt + c d/dx). Our data
  come from random initial conditions and are not invariant -> not applicable as a comparison; related work only.

## First results (2026-12-03): compare_test on the ubuntu + LieNLSD sanity check on the Mac
Cubic, N 1000, noise 1 %, k 0, seed 0; common metrics from compare/evaluate.py.
| method | rhs_err | g_err | hold_err | nu err | time |
|---|---|---|---|---|---|
| our poly baseline | 0.006 | 0.0013 | 3.9e-6 | 0.38 % | minutes |
| our loop, final model | 0.0016 | 0.00008 | 3.7e-6 | 0.17 % | ~1 h chain |
| UPINN, 4000 Adam + L-BFGS | 0.36 | 0.040 (= g_hat ~ 0) | 5.3e-4 | 26 % | 70 min (loaded machine) |
| UPINN, 20000 Adam + L-BFGS | 0.15 | 0.040 (= g_hat ~ 0) | 4.6e-5 | 15 % | 2.5 h (loaded) |
UPINN with its published network (8 x 20 sigmoid) converges very slowly and has not learned g at 20000 steps
(50000 and PINN-SR pending). Present as: UPINN as published + budget study; "the UPINN idea with a good network" = our
MLP / MLP0 baseline; our loop on top.

LieNLSD: singular values S below their absolute threshold; d = number found; distance of the true generators to the
found span.
| derivatives | data set | smallest S (after the two ~1e-6 translations) | d (thr) | true generators |
|---|---|---|---|---|
| data-only fit, sparse (ubuntu) | cubic | 0.059 0.072 0.077 0.100 0.124 0.195 0.217 | 8 (0.2) | scaling 0.27: NOT found |
| PINN baseline, sparse | cubic | 0.024 0.055 0.069 0.115 0.155 0.207 | 7 (0.2) | scaling 0.16: not found |
| finite differences, dense clean | cubic | 0.0086 / 0.077 0.091 0.114 | 9 (0.2) | scaling 0.011: found |
| finite differences, dense clean | g0 | 0.009 0.011 0.066 / 0.113 0.133 | 9 (0.2) | Gal 0.037, scal 0.027, proj 0.10 |
| finite differences, dense clean | heat | 0.0004 0.0009 0.0011 0.0044 0.0074 / 0.050 0.070 | 10 (0.1) | 5 of 6 non-trivial < 0.07; sup_x2 0.26 |
- The port is validated in their regime: on dense clean data it finds the translations exactly and the true symmetries,
  with a visible gap in S (cubic: 0.0086 -> 0.077, factor 9). Their ABSOLUTE thresholds (0.2, 0.1) do not transfer to
  our scales: they keep 9-10 vectors.
- On our sparse noisy data it fails, even with physics-informed derivatives (no gap, scaling not in the span): the
  unsubstituted criterion uses u_t and u_tx of a fitted network directly.
- LADMAP: matches their verbatim code to 1e-7 but does not converge on a toy problem and barely sparsifies.
