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

## Known-operator variants (2026-12-04; user's commits 9d5738b, 2d3555e, 65e213a)
Cubic, N 1000, noise 1 %, k 0, seed 0 (ubuntu, logs/compare_test/deepymod_ko.log; runtime not recorded).
Both variants get our knowledge: known part of eq.F moved to the left (target u_t + u u_x), library = degree-5 polynomial
for g (as our poly arm) + u_xx (nu, always kept).
| method | rhs_err | g_err | nu err | g_hat found (true -u^3) |
|---|---|---|---|---|
| our loop / oracle | 0.0016 | 8e-5 | 0.17 % | -1.002 u^3 |
| our poly baseline (no sparsity) | 0.006 | 1.3e-3 | 0.38 % | -1.12 u^3 + 0.33 u^5 + ... |
| PINN-SR, known backbone | 0.077 | 0.018 | 3.6 % | -1.53 u^3 - 0.62 u^4 (nu 0.0964) |
| DeePyMoD, known operator (p = 5) | 0.105 | 0.023 | 3.2 % | -0.28 u^2 - 1.49 u^3 (nu 0.0968) |
| DeePyMoD, whole RHS unknown (Mac, p = 3) | 0.33 | 0.075 | 15 % | 6 terms, u^3 -3.0, u u_x -0.39 |
| DeePyMoD, known operator (Mac, p = 3, before 65e213a) | 0.135 | 0.025 | 8.8 % | 5 terms, u^3 -0.47 |
| UPINN, 50000 Adam steps | 0.083 | 0.019 | 5.3 % | SINDy: 6 terms |
- With the same knowledge, both library methods are ~50x worse than the loop and ~15x worse than our plain baseline.
- Same error in both: u^3 about 1.5x too large, compensated by a spurious even term (u^2 or u^4); on |u| < 0.8 such
  combinations fit about as well as -u^3. The sparse selection picks one and refits it; the plain baseline keeps all
  coefficients free and stays closer; the scaling symmetry removes the ambiguity (forces g_hat to be exactly cubic).
- Deviations from the published methods (must be named in every reported row):
  - PINN-SR default ADO Adam: lr 1e-4, betas (0.9, 0.999) instead of their lr 1e-3, (0.99, 0.9) (motivated by the
    c10k diagnostic: the network degraded in that Adam phase); zero-norm STRidge columns guarded. Their settings remain
    available via ado_lr / ado_betas.
  - DeePyMoD (65e213a, applies also with known_op off): library recomputed after the checkpoint reload; convergence only
    checked after the first mask update; convergence counter reset when the mask changes. Not yet documented in the
    docstring; proposal: one option (default = their exact logic).

## Sensor layout (ubuntu, 2026-12-05; runs/sensors_test.sh, results/sensors/)
Cubic, 10 sensors x 100 times (N 1000; 750 training / 250 held out, late window), noise 1 %, k 0, seed 0.
(The first attempt failed in 2 s: the ubuntu had no sensor data file; the script now writes it if missing.)
| method | found | nu err | rhs_err |
|---|---|---|---|
| baseline (seed 1) | c3 -1.060, c4 0.061, c5 0.248 | 0.16 % | 0.0065 |
| our loop | scaling as candidate 1.1 (R 0.996, p 0.67, distance 3.5e-6, drift 0.6 deg); false ones rejected (R 5.6, 328, 5.5, 137); final c3 -0.986, others < 1e-3 | 0.16 % | 0.0023 |
| oracle (true scaling) | | 0.11 % | 0.00077 |
| DeePyMoD, whole RHS | u_xx 0.127, u u_x -1.52, u^3 u_x +3.18, no u^3 | 27 % | 0.26 |
| DeePyMoD, known operator | 1: 0.08, u: -1.85, nu -0.026 (negative) | 126 % | 1.09 |
| PINN-SR as published (their ADO Adam) | collapsed: only u_xx 0.050 left; data loss 0.034 | 50 % | 0.73 |
| PINN-SR, known backbone (adjusted Adam) | u_xx 0.0999; g: u 0.017, u^2 -0.024, u^3 -1.49, u^4 -0.62 | 0.14 % | 0.078 |
- The loop behaves as on scattered data (same decisions pattern).
- DeePyMoD breaks down on sensors: its library is evaluated only at the data points, i.e. at 10 x-positions, so the
  network's derivatives between sensors are unconstrained. Methods with collocation points (ours, PINN-SR) bridge the
  gaps. Structural weakness of DeePyMoD's design for sensor data, not a tuning issue.

## Our loop at 10 % noise, sensors (Mac, 2026-12-05; results/sensors_s10/, 16 min incl. oracle)
Cubic, 10 sensors x 100 times, noise std = 10 % of the signal std (PINN-SR's noise level), k 0, default rule.
Data file data/sparse_cubic_N1000_s10_sens.npz generated for this run (new file only).
| pass.cand | decision | R | paired p | R_clean | after training |
|---|---|---|---|---|---|
| 1.1 | accepted | 0.983 | 0.92 | 0.28 | scaling (distance 0.000, drift 0 deg) |
| 1.2 | rejected by the PAIRED TEST only | 1.042 | 0.016 | 3.56 | - |
| 1.3 | rejected (R) | 2.52 | 2e-17 | 147 | nu_hat 0.029 |
| 2.1 | rejected by the PAIRED TEST only | 1.047 | 0.010 | 4.18 | - |
| 2.2 | rejected (R) | 2.41 | 3e-16 | 142 | - |
| | baseline | loop final | oracle |
|---|---|---|---|
| g_hat c1..c5 (true 0, 0, -1, 0, 0) | 0.014, -0.129, -0.833, +0.999, 0.016 | 0.000, 0.001, -0.940, 0.007, 0.003 | |
| rhs_err | 0.063 | 0.0109 | 0.0084 |
| g_err | 0.0133 | 0.0023 | 0.0018 |
| nu err | 1.8 % | 0.13 % | 0.08 % |
- At 10 % noise the R rule alone would have accepted two false candidates (R 1.042, 1.047 <= 1.1); the paired test
  rejected both (p 0.016, 0.010; their R_clean 3.6 and 4.2 confirm they are worse). Direct evidence for the paired test
  in the noisy regime (design notes 15.3-15.5).
- The loop reaches the oracle within 1.3x (rhs_err) and improves the baseline 6x (rhs_err) and 14x (nu error).

### 10 % noise, sensors: all three draws (Mac, 2026-12-05)
| k | accepted | false accepted? | final g_hat c3 | rhs_err base / loop / oracle | nu err base / loop / oracle |
|---|---|---|---|---|---|
| 0 | scaling | no (2 false rejected by the paired test only) | -0.94 | 0.063 / 0.011 / 0.008 | 1.8 / 0.13 / 0.08 % |
| 1 | scaling + 2 more (R 1.016, 1.019; p 0.23, 0.20; R_clean 12.2, 12.1) | YES: Galilean + projective in the span | -0.001 (g_hat ~ 0) | 0.027 / 0.185 / 0.004 | 0.07 / 19.7 / 0.07 % |
| 2 | scaling + 1.2 (R 1.027, p 0.26, R_clean 2.8) + 2.1 (R 1.043, p 0.17, R_clean 3.4) | YES: Galilean + projective in the span | -0.001 (g_hat ~ 0) | 0.067 / 0.145 / 0.024 | 0.60 / 19.1 / 2.7 % |
- k 1 and k 2 repeat the failure of design notes 15.3: false (Galilean/projective-type) candidates pass both R and the
  paired test (p 0.17-0.26); together with scaling they force g_hat = 0 (c -> 0) and nu_hat compensates (error ~19 %).
  R_clean (clean solution, not observable) shows they are 3-12x worse.
- Offline check: a paired test on the COMBINED model would not have caught it either (k 1: R 1.018, p 0.21;
  k 2: R 1.042, p 0.18; n = 250 held-out points). The late window (t > 1.5) with 10 % noise does not have the power.
- So at PINN-SR's noise level the loop is not reliable (1 of 3 draws correct; 2 of 3 worse than the baseline).
  Candidate remedies (not tested): a held-out split with more signal (random instead of late window, the pending
  "held-out split pilot"), averaging several seeds per candidate, more held-out points.

PINN-SR on sensors (6.7 h published, 3.3 h known backbone, one thread each):
- As published it collapses again (network ~ flat, data loss 0.034): the same failure as compare_test, now on
  sensor data. With the adjusted Adam and the known backbone it fits the data at the noise level (5.4e-6) and gets
  nu to 0.14 %, but g_hat has the same wrong shape as on scattered data: u^3 1.5x too large plus -0.62 u^4.
- The loop (c3 -0.986, others < 1e-3) and the oracle (rhs 0.00077) get the shape right: on |u| < 0.8 the data
  cannot tell -u^3 from -1.5 u^3 - 0.6 u^4, the scaling symmetry can.

### 10 % noise, sensors: random held-out split instead of the late window (Mac, 2026-12-05; results/sensors_s10_random/)
holdout = "random" (26 %, seed 0): 762 training / 238 held-out points, 25 % of them at t < 0.5 (late window: none).
| k | late window: outcome | random split: outcome | random: rhs_err base / loop / oracle | nu err base / loop |
|---|---|---|---|---|
| 0 | scaling only (correct) | TRUE scaling REJECTED by the paired test (R 1.010, p 0.0065); nothing accepted | 0.035 / 0.035 / 0.016 | 0.42 / 0.42 % |
| 1 | scaling + 2 false -> g_hat ~ 0 | scaling + 1 false (R 1.015, p 0.21); c3 -0.86 | 0.029 / 0.027 / 0.004 | 0.51 / 1.62 % |
| 2 | scaling + 2 false -> g_hat ~ 0 | scaling + 2 false (one Galilean, R 1.034, p 0.10) -> g_hat ~ 0 | 0.062 / 0.145 / 0.024 | 2.9 / 18 % |
- The random split does NOT fix it (k 2 unchanged, k 1 milder, k 0 now wrong the other way: a true symmetry rejected).
- True and false candidates overlap in R on noisy held-out data (true 0.987-1.010, false 1.015-1.034), while their
  error against the clean solution separates clearly (R_clean true <= 1.03, false >= 1.63): the information is there,
  the ~240 noisy held-out points do not resolve it. Not a matter of which points are held out but of how many.
- Next ideas (not tested): use all observations for testing via k-fold cross-validation (about 4x more test points);
  several training seeds per candidate (averages out fit-to-noise); more observations per data set.

## PINN-SR port check on THEIR Burgers data (ubuntu, 2026-12-07; runs/pinn_sr_port_check.sh, results/pinn_sr_their_data/)
Their burgers.mat, their seed-1234 sensor draw (10 sensors x 101 times, 808 training points), 10 % noise,
N_f 50000, compare/pinn_sr.py unchanged (only x shifted to [0, 16), see runs/pinn_sr_their_data.py).
Paper (Fig. 2a): u_t = -1.009 u u_x + 0.099 u_xx, mean error 0.88 %.
| run | terms found | u u_x | u_xx | mean rel err | data loss | hours (1 thread) |
|---|---|---|---|---|---|---|
| published ADO Adam (lr 1e-3, betas 0.99/0.9) | {u u_x, u_xx} | -1.0201 | 0.09982 | 1.09 % | 3.11e-4 | 9.2 |
| adjusted ADO Adam (lr 1e-4, betas 0.9/0.999) | {u u_x, u_xx} | -1.0143 | 0.10066 | 1.05 % | 3.07e-4 | 9.2 |
| adjusted + known backbone (our comparison mode) | {u_xx} (all 6 g terms dropped) | fixed -1 | 0.09978 | 0.22 % | 3.05e-4 | 3.7 |
- All three PASS: exact terms, coefficients within ~1 % of the truth, as in the paper (1.05-1.09 % vs their 0.88 %;
  the gap is within what the collocation draw explains: scipy LHS instead of pyDOE, float64).
- The published Adam did NOT collapse here (10 % noise, their data); the collapse we saw was on our 1 %-noise data, so
  the switch to the adjusted Adam stays a documented deviation, and on their data both settings give the same result.
- Conclusion: the port reproduces the paper; PINN-SR results on our data reflect the method, not the port.

## DeePyMoD port check on THEIR Burgers example (ubuntu, 2026-12-08; runs/deepymod_port_check.sh, results/deepymod_their_data/)
Their examples/PDE_Burgers.ipynb (5 % noise, threshold 0.1) and PDE_Burgers_noise.ipynb (100 % noise, threshold 0.3):
exact delta-peak Burgers solution (nu 0.1, A 1), x in [-3, 4] x t in [0.5, 5], 2000 random samples, their seeds and
settings (4 x 50 network, poly order 2, conv delta 1e-4); compare/deepymod.py train() with their_logic True / False.
| noise | logic | terms | u_xx | u u_x | mean rel err | iterations | theirs (published, float32 GPU) |
|---|---|---|---|---|---|---|---|
| 5 % | theirs | {u_xx, u u_x} | 0.0957 | -0.9974 | 2.3 % | 7876 | 0.0951 / -1.0045 (2.7 %), 8225 it. |
| 5 % | ours (65e213a) | {u_xx, u u_x} | 0.0957 | -0.9974 | 2.3 % | 7876 | |
| 100 % | theirs | {u_xx, u u_x} | 0.0641 | -1.0632 | 21.1 % | 6301 | 0.0676 / -1.0867 (20.4 %) |
| 100 % | ours | {u_xx, u u_x} | 0.0641 | -1.0634 | 21.1 % | 6401 | |
- All four PASS: exactly the true terms, coefficients and errors at the level of their published runs (the remaining
  differences: float64 CPU vs float32 GPU, our train/test split and initialisation seeds). Wall time ~11 min for all 4.
- The three loop changes of 65e213a make no difference here (identical at 5 %, 2e-4 apart at 100 %). Final runs use
  their_logic = True (default), so DeePyMoD is reported exactly as published; no deviation left to document except
  float64 and, for the known-operator variant, the known_op option itself.
- Conclusion: the port reproduces their examples; DeePyMoD's results on our data (e.g. the breakdown on sensor
  layouts) reflect the method, not the port.
