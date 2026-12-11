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

## Results: blocks mlp and kdv (ubuntu, finished 2026-12-09; tables notes/final_tables/{mlp,kdv}.md,
## experiments/final_eval.py; correct = accepted vector within sin 0.1 of span{true generators} in scaled coordinates)
Block mlp (MLP0, N 1000, scattered, noise 1 / 10 %, k 0-2; median rhs_err over the 6 chains per source):
| source | true found | false accepted | rhs_err base / loop / oracle / UPINN | loop < base |
|---|---|---|---|---|
| g0 | 6/6 | 0 | 0.0115 / 0.0050 / 0.0070 / 0.062 | 5/6 |
| burgers_const | 6/6 | 3 (all at 10 %) | 0.0107 / 0.0057 / 0.0009 / 0.039 | 5/6 |
| cubic | 2/6 | 0 | 0.0221 / 0.0146 / 0.0671 / 0.274 | 2/6 |
| rd_cubic | 1/6 | 0 | 0.0309 / 0.0321 / 0.125 / 0.398 | 0/6 |
| cubic_e01 (control) | - | 0 | 0.0228 / 0.0228 / 0.0228 / 0.162 | (unchanged) |
- No polynomial assumption needed where the symmetry constrains g strongly (g0, burgers_const): all true symmetries
  found in all 12 chains, rhs_err about halved, close to the oracle. Control cubic_e01: nothing accepted (6/6).
- Homogeneous sources with MLP0 (cubic, rd_cubic): the ORACLE is worse than the baseline in 9 of 12 chains (rhs up to
  3-5x, nu err up to 17-19 %): enforcing the exact scaling with a free network pulls g_hat away from the data and nu
  compensates. The loop rejects the scaling in 9 of 12 chains, and its final model is at least as good as the oracle
  in the same 9; it accepted the (correct) scaling in 3 (cubic k0 at both noise levels: rhs 5x / 2x better than
  the baseline; rd_cubic 10 % k0: rhs worse 0.020 -> 0.031, nu err better 3.4 -> 0.8 %). With MLP0 the oracle is
  not an upper bound for these sources. Cause: see "Why the MLP0 oracle fails on cubic" below.
- burgers_const at 10 % noise: 1-3 false vectors accepted next to the two true ones; loop better than base in 2 of 3.
- g0 noise 1 % k1: all 3 true symmetries accepted one by one, but the combined model failed the refit test, so the
  final model is the baseline (oracle 8.6e-5 vs base 2.1e-3: a missed gain).
- UPINN (same data, same F(u) prior) is far worse in every chain: median rhs_err 4-17x the baseline, nu err 3-100 %
  (not converged with 4000 Adam + 2000 L-BFGS, as found earlier).
Block kdv (poly / poly0, N 1000, noise 1 %, scattered, k 0-2):
| source | true found | false accepted | rhs_err base / loop / oracle | loop < base |
|---|---|---|---|---|
| kdv_const | 3/3 | 0 | 0.0301 / 0.00083 / 0.00034 | 3/3 |
| kdv_g0 | 2/3 (k1: nothing accepted) | 0 | 0.0159 / 0.0103 / 0.0079 | 2/3 |
| kdv_cubic (control) | - | 1/3 (k0) | 0.0151 / 0.0151 / 0.0151 | 0/3 |
- kdv_const: rhs_err 18-36x better than the baseline, near the oracle. kdv_cubic k0: the false scaling accepted
  again (the limitation found in the pilot and in the offline refit check; now 1 of 3 experiments).
- Wall time per KdV chain (one thread): 15-24 h when candidates are trained, 3.5-4 h otherwise (estimate was 11 h).

### Why the MLP0 oracle fails on cubic / rd_cubic (checked 2026-12-09, no training; scripts notes/mlp_oracle_check/)
1. Not a conflict between the symmetry and the data: the exact law (g = -u^3, nu = 0.1) has symmetry residual 1e-32
   with ANY network. With the exact law fixed and only the baseline's network refitted (500 L-BFGS, data + PDE), the
   ORACLE'S OWN objective (data + PDE + mu sym) is lower than at the oracle's trained model in 17 of 18 runs: by
   1.0-1.2x in the good oracle runs, by 3-8x in the bad ones at 1 % noise (e.g. cubic 1 % k2: 2.2e-5 vs 4.0e-6).
   So the bad oracles are an OPTIMISATION failure: the training stops far above a reachable, better point.
2. Mechanism: for an MLP g_hat the symmetry residual is linear in g_hat, so L_sym scales with its amplitude squared
   (baseline g_hat x a: L_sym x a^2 exactly, 0 at g_hat = 0). An MLP is never exactly homogeneous (|u g' - 3 g| > 0),
   so shrinking g_hat always lowers L_sym, and nu takes over part of the damping of -u^3. In the bad runs
   c3 (fit of g_hat to c u^3) shrinks from about -1 to -0.55 ... -0.01 and nu rises 8-19 %, with data, PDE AND
   symmetry losses all above the good runs (data/noise 3-7 at 1 %). A poly g_hat has no such valley: c u^3 is exactly
   homogeneous for every c, so L_sym does not pull the amplitude down (hence the poly oracle works).
3. Consequence for the loop: the candidate trainings use the same training, so with MLP0 they inherit this failure
   and the refit test rejects the scaling -- correctly for the model that was trained, but the symmetry itself is
   true. Paper: report as a limitation of enforcing a homogeneity-type symmetry on a free network (no polynomial
   assumption) with mu = 1 from the start; possible remedies (future work, not tested, code frozen): start the
   symmetry training from the baseline's weights, or ramp mu up.
4. Did the old rule (R <= 1.1 AND held-out paired test) have the same problem? (notes/mlp_oracle_check/
   old_rule_replay.py: old rule replayed on all 130 MLP0 candidates with the stored models, candidate level, the
   duplicate check applied to both rules.) The stuck trainings are the same (same training code, the rule only
   decides afterwards); what differs is what the rule does with them:
   | cubic + rd_cubic, MLP0 | n | old rule accepts | refit accepts |
   |---|---|---|---|
   | 1 %: true scaling, trained model degraded (rhs > 1.5x base) | 7 | 0 | 0 |
   | 10 %: true scaling, trained model degraded | 9 | 6 | 1 |
   | 10 %: false vector | 8 | 3 | 0 |
   At 1 % the stuck runs miss the data visibly (R 1.3-8), both rules reject them. At 10 % the noise hides it (R 0.94-1.03,
   e.g. cubic 10 % k1: rhs 0.044 -> 0.088, nu err 1.2 -> 10.8 %, R 1.03, p_hold 0.10) and the old rule would have
   ACCEPTED 6 of 9 degraded models (+ 3 false vectors); the refit test rejects 8 of 9 (and every false one). So the
   old rule had the problem worse: it would have put the degraded models into the final result. Improving true
   candidates: both rules accept the same (1+1 cubic/rd_cubic, 11+11 of 29 g0/burgers_const). Other false vectors
   (g0/burgers_const 10 %): old 9 of 22, refit 6 of 22; cubic_e01: old 1 of 12, refit 0.
   The earlier MLP (pin_zero) tier runs with the old rule showed the same symptoms (design notes 15.6/15.7: cubic
   noise 3 MLP, g_hat -> ~0 and nu error 8 -> 20 %), then attributed to false mixtures; consistent with this
   mechanism, not re-checked (those models are on the prototype results).

### MLP0 block: further analysis (2026-12-10, read-only except two refits on the Mac)
Summary table (median over k, min-max; rhs / g / nu errors, base / loop / oracle / UPINN):
notes/final_tables/mlp_summary.md (experiments/mlp_summary.py). Figure of g_hat(u): notes/figures/mlp_g_hat_k{0,1,2}.pdf
(notes/figures/make_mlp_g_figure.py).
- Loop vs baseline: never worse in rhs_err except 2 of 30 chains (burgers_const 10 % k0, rd_cubic 10 % k0).
  g0 / burgers_const: rhs 1.3-3x better, g_err 10-100x better (1 %); cubic / rd_cubic: mostly unchanged (scaling
  rejected, final = baseline).
- UPINN: rhs_err 4-17x the baseline everywhere, nu error 3-100 %. On cubic, rd_cubic, cubic_e01 its F(u) is ~flat
  (g_hat ~ 0, figure). On the constant sources its g_err is NOT worse than our baseline (g0 10 %: 1.6e-3 vs 4.9e-3;
  burgers_const 10 %: 4.1e-3 vs 1.0e-2): its smooth 8 x 20 sigmoid F stays near a constant, which happens to be the
  truth there; the loss is in nu (not converged). Report it honestly: UPINN's g_err advantage on g = const is a prior
  effect, not identification (it is also flat where g = -u^3).

#### burgers_const at 10 % noise: the false acceptances
True: Galilean + scaling_const. Accepted beyond them: k0 2, k1 1, k2 3 vectors (distance to the true span 0.54-1.0).
Their non-true parts are mostly the PLAIN scaling (x d/dx + 2t d/dt - u d/du, without the t, t^2 deformation) and
mixtures with u^2 / t u terms. Refit p of the false ones: 0.13-0.97 (k2 up to 1.0, i.e. the refit error was LOWER).
Effect on the final model:
| k | base rhs / nu err | candidate models of the false vectors (rhs) | final rhs / nu err | oracle rhs |
|---|---|---|---|---|
| 0 | 0.0159 / 3.8 % | 0.030, 0.021 (worse) | 0.0269 / 1.9 % (rhs WORSE) | 0.00064 |
| 1 | 0.0184 / 3.8 % | 0.015 | 0.0101 / 1.7 % | 0.0088 |
| 2 | 0.0417 / 11 % | 0.013, 0.010, 0.014 (better) | 0.0174 / 2.9 % | 0.0128 |
- At 10 % noise the refit test has little power against vectors close to a true one: the law changes stay inside the
  noise. Where the baseline is poor (k2, nu err 11 %), even a partly wrong constraint helps; at k0 two false vectors
  made rhs 1.7x worse (nu still better) and cost the oracle's 25x gain.
- Same limit as kdv_cubic / cubic_e003 with poly: the false-accept rate at high noise is set by the test's power.

#### g0 1 % k1: why the combined model (3 true symmetries) failed (notes/mlp_g0_k1_check/refit_clean.py)
Pass 1 accepted Galilean, scaling, projective one by one (refit p 0.37, 0.074, 0.051: already marginal); the combined
model failed (p 0.026), so the final model is the baseline. Re-running both refits reproduced p 0.0255 exactly:
| refit of | MSE vs noisy obs, all | train | held-out | MSE vs CLEAN u, all | held-out | rhs_err | nu err |
|---|---|---|---|---|---|---|---|
| baseline law | 6.605e-6 | 7.080e-6 | 5.110e-6 | 1.229e-7 | 4.72e-8 | 2.1e-3 | 0.19 % |
| combined law | 6.660e-6 | 7.172e-6 | 5.050e-6 | 1.230e-7 | 1.83e-8 | 4.3e-4 | 0.04 % |
(noise variance 6.70e-6.) The combined law is the better one (rhs 5x, nu 5x, held-out clean error 2.6x lower) and its
refit is as close to the clean solution as the baseline's; it loses only 0.8 % on the TRAINING points against the
noisy observations: the free MLP0 law lets the network follow a little more noise there. With ~1000 paired points
this tiny difference is "significant" (t 1.95). A false rejection of the refit test: comparing against noisy
observations at the training points rewards the more flexible law. Not fixable under the freeze; report it as the
test's conservative side (it costs gains, never correctness). Possible remedy (future work): refit test on held-out
points only, or a two-sided margin.
