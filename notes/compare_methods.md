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
