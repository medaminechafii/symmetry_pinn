# Design proposal: the symmetry loop (propose from the SVD, enforce, test, repeat)

Status: PROPOSAL for review (2026-11-26). Sections 1, 2.5-2.7 and 8.3 are SUPERSEDED by section 9 (2026-11-27);
the parts 2.1-2.4 (held-out, proposing, cleaning, general loss) still apply.
Idea: the user's (one candidate at a time from the SVD, enforce it, keep it if it does not hurt, re-check, continue).
Evidence it can work: section 11 of week6_learned_g_stage1.md (the true symmetries are within the first 2-3 SVD candidates).
Evidence for the test step: section 10 (the SVD cannot reject a false symmetry, so something else has to).

---------------------------------------------------------------------------------------------------------------------

## 1. The loop in one view

```
0. split the data: training points + held-out points (fixed split, the same for every run of this data set)
1. stage 1 on the training points            -> model M0 (g_hat, nu_hat); held-out error E0
   accepted = []                              (list of accepted generator vectors)
2. ROUND: SVD of the CURRENT learned equation (network jets, current g_hat, nu_hat)
          drop d/dx, d/dt; remove the directions already accepted
          candidates = the next 2 singular vectors (A, then B)
3.   for each candidate v (A first):
         train from scratch with  L_data + lambda L_PDE + mu * sum over (accepted + [v]) of L_sym(v)
         held-out error E_v
         if E_v <= (1 + delta) * E_current:  accept v, current model := this one, go to 2 (next round)
4.   no candidate accepted in this round -> STOP
5. result: the last accepted model (its g_hat, nu_hat) and the list of accepted generators
```
Limits: at most 3 rounds (our 30-field basis has at most 3 non-trivial symmetries for these equations).

## 2. The parts, one by one (what / why / where the math comes from / is it needed)

### 2.1 Held-out points
What: before training, set aside part of the observation points. They are never used in training; at the end we compute
the mean squared difference between the network's u and the observed u at those points (same formula as L_data).
Why: the decision must come from the data, not from the SVD (circular) and not from the training loss (the network
already fits the training data down to the noise, so a true symmetry cannot lower it; section 9 / mu pilot).
Two ways to choose the held-out points:
- (a) random 20% of the points.
- (b) RECOMMENDED: a time window, all points with t > 1.5 (about 25%). The PDE loss still covers all t, so in that window
  the network's u is mainly produced by the learned equation ("predict the future"). A wrong g_hat should show there much
  more than at random points in between training points, where the data alone pin u down.
Needed: yes. Code: a --holdout option in pinn_oracle (split and stored error), small.

### 2.2 Proposing candidates
What: the same 30-column SVD as sections 8-11, but with the NETWORK's jets (u, u_x, u_xx, u_xxx by autograd) instead of
the true jets, because in real use the true solution is unknown. Drop the two numerically zero values (d/dx, d/dt).
Remove the already accepted directions (project them out), so the same symmetry is not proposed twice.
Why "remove accepted": after we enforce A, the SVD will show A as an exact symmetry, because we forced it (circular).
It carries no new information, so it is removed, and the next candidate is the next new direction.
About the idea "re-check the SVD and A gets refined": for the same reason this does not happen by itself. Enforcing v
makes v the null vector of the new equation, so the SVD gives v back unchanged. If the candidates need cleaning, see 2.3.
Needed: yes. Code: reuse the functions of stage0b_general / raw_vs_sub_learned (network jets exist there).

### 2.3 Optional: cleaning a candidate (sparsification)
What: write the candidate in the original coefficients (xi, tau, phi on 1, x, t, u, ...), scale so the largest is 1, set
the components below 0.1 to 0, renormalise.
Why: the candidates are 5-30 deg off the true symmetries (section 11), probably because of many small wrong components.
True symmetries are simple (scaling has 3 non-zero entries: x d/dx + 2t d/dt - u d/du). Enforcing a slightly wrong
generator may hurt the fit and get a true symmetry rejected.
Assumption it adds: "symmetries are sparse in the basis". Common (LieNLSD sparsifies too), but it is an assumption.
Can be checked BEFORE any training, data-free: rerun the alignment check with cleaned candidates and see if res drops.
Needed: optional. Decide after that cheap check.

### 2.4 The general symmetry loss for a candidate vector v
What: the SVD matrix has one column per basis field; each column is the substituted symmetry condition of that field,
evaluated with g_hat, g_hat', nu_hat. A generator v (30 numbers) is a symmetry of the learned equation exactly when the
combination sum_i v_i * column_i is zero at every point. So the loss is
    L_sym(v) = mean over the collocation points of ( sum_i v_i * column_i / scale_i )^2
where scale_i is the RMS size of column i, fixed at the moment the SVD was taken (the same normalisation the SVD used,
so v means the same thing in the loss as in the SVD).
Where it comes from: this is exactly the condition the SVD tests (no new math). It is linear in v, which is also why a
mixture of symmetries is a symmetry. The substituted form has no multiplier lambda, so it works for any v, not only for
the hand-written scaling and Galilean; projective is included automatically.
As in the mu pilot, the network jets are detached: the gradient reaches only g_hat and nu_hat.
Checked already: the 30 columns evaluate in torch with gradients; the scaling vector gives 3e-16 on the exact cubic
equation, the Galilean vector does not.
Validation before use (tests):
- v = d/dx gives L_sym = 0 for any g_hat.
- v = exact scaling vector: training with it must give what the hand-written scaling loss gave in the mu pilot
  (c1, c2, c4, c5 -> about 0, c3 free). This also fixes mu for the new loss (its size differs from the old one).
Needed: yes; this is the main new code.

### 2.5 Training each candidate
From scratch, same seed and same split as the baseline, so baseline and candidate differ ONLY by the added loss.
(Continuing from the previous model would be cheaper but then the comparison depends on the history.)

Saving and going back (user's point): every trained model is saved (network, g_hat, nu_hat, the split, the list of
generators it was trained with). "current model" is only replaced when a candidate is ACCEPTED. On rejection the loop
goes back to the saved current model and its accepted list, so a false candidate leaves no trace in later rounds.
With training from scratch this is automatic (the rejected model is simply not used further); with continued training
(option 5 in section 7) it is essential: save a checkpoint before trying a candidate and restore it on rejection.

### 2.6 The decision rule
R = E_v / E_current (held-out error with the candidate / without). Accept if R <= 1 + delta.
delta must be fixed before the real runs. Proposal: a small pilot on ONE data draw of cubic (k = 0) with two known
anchors: the exact scaling vector (true -> R should be about 1 or below) and the Galilean vector (false for cubic: it
forces g = 0 -> R should be clearly above 1). Set delta between them, then never change it for the other runs.
All R values are reported anyway, so the reader can see how clear the separation is.
DECIDED (user, 2026-11-26): delta is fixed after some experimental runs (pilot) and written down before the real
loop runs. Pilot = exact scaling on cubic (chance fluctuation of R for a true symmetry), Galilean on cubic as the
clearly false anchor. Caveat: the pilot does not measure nearly-true false symmetries (eps 0.1); the evaluation does.

### 2.7 Stop rules
Try at most 2 candidates per round (A, then B); stop when neither is accepted; at most 3 rounds.

## 3. How to show it works (evaluation)
Data sets with a known answer:
| data | expected accepted |
|---|---|
| g0 | 3 directions (scaling, Galilean, projective, possibly as mixtures) |
| cubic | 1 (scaling) |
| eps = 0.1 | 0 |
| eps = 0.03 | 0 by truth; probably 1 in practice (below the resolution found in section 10) |
For every run report: accepted vectors (and, for reading only, their res to the true symmetries), all R values, and the
final err_g and nu error compared with stage 1 and with the true-generator runs (mu pilot).
The thesis claim is supported if: g0 and cubic get their true symmetries, eps 0.1 gets none, and the final err_g is
close to the true-generator result.

## 4. Cell and cost
Start: poly arm (coefficients are readable), N = 1000, sigma = 1% (best candidates in section 11), k = 0-2, seed 0 only
(poly seeds agree to about 0.01). MLP and harder cells later if it works.
Trainings per (data set, k): cubic about 4, g0 about 6, eps about 3 -> about 60 trainings + about 6 for validation/pilot.
Each (data set, k) chain runs sequentially; 12 chains on 6 cores.

## 5. Order of work
1. General symmetry loss L_sym(v) in torch + tests (2.4).
2. --holdout in pinn_oracle, held-out error in metrics (2.1).
3. SVD from network jets + "remove accepted" (2.2).
4. (optional) data-free check of the cleaning (2.3).
5. Pilot: validation with the exact scaling vector (fixes mu), anchors for delta (2.6).
6. Loop driver discovery/sym_loop.py: one (data set, k) chain end to end, every round logged to a jsonl.
7. Full evaluation (3).

## 6. Risks
- A wrong symmetry may be cheap (the c3 - nu trade-off of section 9): the held-out error may hardly rise for eps 0.03 or
  even 0.1. The time-window split is chosen to make this less likely; the eps 0.1 row will show it.
- Candidates are 5-30 deg off: a true symmetry could be rejected because the candidate is not exact (2.3 helps).
- Network jets instead of true jets: candidates may be somewhat worse than in section 11.
- delta is a choice; fixed in advance on cubic k = 0 only.

## 7. Decisions for the user
1. Held-out: time window t > 1.5 (recommended) or random 20%?
2. Cleaning (2.3): check it first data-free, or leave it out?
3. Start cell: N = 1000, 1%, poly (recommended), or noise-free?
4. delta: from the two-anchor pilot (recommended), or a fixed number such as 0.1?
5. Training each candidate from scratch (recommended) or continuing from the previous model?

## 8. Decisions and implementation log
2026-11-26 (user): held-out = time window t > 1.5 (260 of 1000 points for k = 0); each candidate trained FROM SCRATCH;
delta fixed after a pilot (section 2.6), written down before the loop runs. Still open: cleaning (2.3), start cell.

Implemented (2026-11-26):
- pinn/sym_general.py: general loss L_sym(v) (section 2.4). `python -m pinn.sym_general --test`, all OK:
  d/dx, d/dt give 0 for any g (and zero gradient); on exact cubic scaling gives 1e-32, Galilean / projective > 0;
  on exact g0 all five give ~1e-33. For a perturbed polynomial g the general residual is EXACTLY proportional to the
  hand-written one (misfit 1e-15): scaling 1.90 x (u g' - 3 g), Galilean 1.31 x (-g'). So L_general = 3.6 x L_old for
  scaling: mu = 1 here is about mu = 3.6 of the mu pilot (where mu >= 0.1 already cleared c1, c2, c4, c5). mu = 1 is used.
- pinn_oracle: --holdout T (trains on t <= T; stores err_hold vs the noisy held-out observations and err_hold_clean vs
  the clean u), --gen-file (general loss); runs.load_rows(holdout=None) keeps holdout runs out of all older analyses.
- discovery/make_gen_file.py: column scales from the baseline model (network jets at its collocation points), fixed.
- run_delta_pilot.sh (12 trainings) + experiments/delta_pilot.py (summary).
Observation from a short smoke run (300 Adam steps, not a result): at sigma = 1% the held-out error against the noisy
observations is dominated by the noise (3.7e-6 vs 5.8e-8 against the clean u). So R based on noisy observations is
pulled toward 1; a wrong g_hat must change u a lot in t > 1.5 to show. The pilot will show whether this is a problem.

### 8.1 Decision rule FIXED (user, 2026-11-26, from the delta pilot, section 12 of week6_learned_g_stage1.md)
- Two settings, sigma 1% and noise-free, each with its own delta; both turned out equal:
  reference E_current = the BETTER (smaller held-out error) of 2 baseline seeds; accept a candidate if R <= 1 + delta,
  delta = 0.1 (sigma 1% and sigma 0, poly arm).
- Pilot values with this reference: scaling (true) R 0.95-0.99 (1%), 0.05-0.67 (0%); Galilean (false) R 11-12 (1%),
  689-10626 (0%). Seed-1 baseline vs seed-0 differed by up to 12x without noise: why one baseline is not enough.
- Development runs: candidates trained with 1 seed (faster; known small asymmetry against the candidate).
  FINAL evaluation runs: candidates ALSO best of 2 seeds (fair comparison, about twice the cost).
- Allowed before the real loop runs: more baseline seeds (3 would be better). NOT allowed after seeing loop results:
  any change of delta or of the reference rule.
- MLP arm: own pilot (run_delta_pilot.sh MLP), delta fixed the same way before any MLP loop run.

### 8.2 g0 one symmetry at a time (user's idea; "perfect proposals" reference for the loop)
run_g0_steps.sh, summary experiments/g0_steps.py. g0, poly, N 1000, held out t > 1.5, sigma 1% and 0, k 0-2.
Same general loss (no new math), TRUE generators chosen by hand: scaling -> scaling+Galilean -> all three (cumulative,
the order the loop would add them), then Galilean alone and projective alone (optional: which symmetry does the work).
With several generators the loss is the MEAN over them, so each gets weight mu/m. Reference = better of 2 baseline seeds.
Measures: R, err_g (true g = 0), nu error. 42 trainings. Runs after the MLP delta pilot (run_overnight.sh).

### 8.3 Decision rule UPDATED (user, 2026-11-27, option a; after section 13 of week6 notes, before any loop run)
Problem found: noise-free, once g_hat is exact the held-out error sits at the optimiser floor (1-5e-9) and moves by
up to ~50% between runs; compared with the PREVIOUS model, 4 of 6 true later steps on g0 had R 1.16-1.49 (rejected).
Rule (all rounds, sigma 1% and 0, poly and MLP): every candidate is compared with the BASELINE (better of 2 seeds,
no symmetry loss), not with the previous model:
    R = E(accepted symmetries + candidate) / E(best baseline),   accept if R <= 1.1.
Pilot / g0 values with this rule: true steps 0.914-0.992 (1%), 0.010-0.119 (0%); Galilean on cubic 11-12 (1%), >= 380 (0%).
Known weakness: if earlier true symmetries lowered the error a lot (noise-free: up to 100x), a later MILDLY false
symmetry can raise it again and still stay below 1.1 x baseline. Very wrong ones are still caught.
Deferred (user, for later): false symmetry AFTER a true one (cubic: scaling+Galilean, scaling+projective vs scaling;
12 trainings) -> shows how large this weakness is. The eps data in the final evaluation test the mild case.


## 9. THE LOOP, final version (user's design, 2026-11-27). Supersedes sections 1, 2.5-2.7 and 8.3.
Idea (user): every candidate gets its OWN training "baseline + that one symmetry" and is compared with the baseline;
the accepted ones are then trained together. A better model may reveal new candidates -> repeat in passes.

```
parameters: max_rejections (2), max_candidates (5), max_passes (2), delta (0.1), mu (1), n_base_seeds (2)

0. split: train on t <= 1.5, held out t > 1.5
1. BASELINE B: stage 1 (L_data + lambda L_PDE), n_base_seeds seeds, keep the one with the smaller held-out error E_B
   accepted = [],  model M = B
2. PASS p = 1, 2, ..., max_passes:
     a. SVD of model M (network jets, g_hat, nu_hat); drop d/dx, d/dt; remove the directions in `accepted`
        candidates = the next singular vectors, in order (smallest singular value first)
     b. for each candidate v, until max_rejections rejections or max_candidates tried:
          train B's setup + mu L_sym(v)   (from scratch, same seed and split; v ALONE)
          R = E_v / E_B;   accept (add v to `accepted`) if R <= 1 + delta, else reject
     c. if no new candidate was accepted in this pass -> STOP
     d. COMBINED training: B's setup + mu L_sym(all accepted)   -> new model M (u, g_hat, nu_hat all retrained)
        final check: R_comb = E_M / E_B <= 1 + delta; if it fails, report it (a candidate that passed alone is
        suspicious together) and keep the previous M
3. RESULT: the last M (g_hat, nu_hat) and the list `accepted`
```
Why tested alone against the baseline: this is exactly the situation the pilot calibrated (true 0.93-1.00 at 1%,
0.01-0.17 noise-free; false >= 11). No comparison between two models that are both at the optimiser floor (the
noise-free problem of section 13.2), and a false candidate cannot hide behind the gains of earlier true ones.
Why passes: the combined model has a better g_hat, so its SVD can show symmetries the baseline's SVD missed
(g0: once Galilean forces g_hat = 0, scaling and projective become exact). New candidates are still tested alone
against B: the better model only supplies better candidates, the test stays the calibrated one.
Removing accepted directions: they appear exact in the SVD of M only because they were enforced (circular).
Consequences of accepted symmetries may appear as new candidates; they are tested like any other candidate.
Expected: cubic -> scaling in pass 1, nothing in pass 2; g0 -> up to 3 directions; eps 0.1 -> none.
Saving: every training is saved (network, g_hat, nu_hat, split, generators), every decision logged (jsonl).
Development runs: 1 seed per candidate; final evaluation: candidates best of 2 seeds (section 8.1).
Deferred: false symmetry after a true one (cubic scaling+Galilean / scaling+projective) now mainly tests the combined
check of step d.

## 10. Implementation (2026-11-27, branch loop-prototype)
- discovery/sym_loop.py: one chain (name, N, sigma, k). Trainings via pinn.pinn_oracle (subprocess; existing runs are
  skipped and read back, so the pilot baselines are reused). Column scales fixed from B for the whole chain.
  Candidates: SVD of M's normalised columns restricted to the orthogonal complement of {d/dx, d/dt, accepted}
  (exact projection instead of "drop the 2 smallest"). If only one symmetry is accepted in total, its own run is the
  combined model (no duplicate training). Log: results/oracle/loop/<chain>.jsonl.
- run_loop.sh: 24 chains (cubic, g0, cubic_e01, cubic_e003 x sigma 1, 0 x k 0-2), poly, defaults of section 9.
- experiments/loop_summary.py: per chain R and decision of every candidate, combined checks, final nu error / c,
  res of the true generators to the accepted span.
Smoke tests (Mac, 50 Adam steps, not results): all paths run (baseline, SVD, accept, reject, combined, pass 2, stop).
One observation to watch in the real runs: in a 50-step cubic noise-free test the first candidate was within
res 0.02 of scaling but gave R = 3.3 (rejected). Likely the under-trained models, but an inexact candidate enforced
with mu = 1 could also be rejected in the real runs (risk in section 6; cleaning 2.3 would be the fix).

## 11. First loop results and the cleaning test (2026-11-27)
Ubuntu run (uncleaned, partial): cubic candidate 1 is close to scaling (res 0.04-0.13; 0.40 once) but REJECTED in 5 of 6
chains (R 4.3-19 noise-free, 1.7-4.3 at 1%; one accepted at 1.04). Exact scaling in the pilot: 0.05-0.15 / ~0.95.
Wrong candidates (res ~1) correctly rejected (R 1.2-5515). g0: candidate 1 is a mixture of true symmetries (span3
0.004-0.08), accepted in all 5 finished first steps (R 0.39-1.005).
Data-free cleaning check (discovery/clean_check.py, thr 0.1): cubic candidate 1 -> exactly xi:x, tau:t, phi:u kept,
res 0.009-0.018 (raw 0.035-0.133) in 5 of 6 chains; kept ratios 0.49-0.50 : 1 : -0.51..-0.53 (exact 0.5 : 1 : -0.5).
Training test on the Mac (--clean 0.1, cubic k0, pass 1; Mac retrains its own baselines, so not identical to ubuntu):
| | res raw -> cleaned | R cleaned (ubuntu raw R) | c of the candidate run |
| noise-free | 0.065 -> 0.008 | 2.37 (19.4) | c3 -1.011, c5 0.066 |
| 1% | 0.127 -> 0.017 | 2.15 (1.72), R_clean 27 | c3 -0.876, c5 0.108 |
Still rejected. Cleaning removes the extra components but not the ~4% error in phi:u. For u_t + u u_x = nu u_xx + g a
generator a x d/dx + b t d/dt + c u d/du can only be a symmetry if b = 2a and c = -a (u_t, u u_x, nu u_xx must scale
alike); with c = -1.04 a no g works, so the loss still bends g_hat (c5 not cleared, c3 off at 1%).

### 11.1 Full ubuntu run (24 chains, uncleaned, 2026-11-27)
Accepted per chain (k = 0, 1, 2):
| data | expected | noise-free | 1% |
|---|---|---|---|
| cubic | 1 (scaling) | 0, 0, 0 | 0, 0, 1 |
| g0 | up to 3 | 1, 1, 1 (mixture of Gal./proj.; scaling cand. rejected R 27-30) | 2, 3, 3 (k1, k2: all three, res 0.02-0.07) |
| eps 0.1 | 0 | 0, 0, 0 | 0, 0, 0 |
| eps 0.03 | 0 (probably 1) | 0, 0, 0 | 0, 0, 1 |
Scaling-like candidate 1, noise-free (res to scaling -> R):
  cubic (TRUE):    0.08 -> 19.4,  0.04 -> 7.0,  0.05 -> 4.3
  eps 0.03 (false): 0.11 -> 25.3, 0.04 -> 3.6,  0.17 -> 21.3
  eps 0.1 (false):  0.23 -> 77.3, 0.12 -> 12.7, 0.25 -> 44.4
-> R grows with the candidate's distance from scaling, whether scaling is true or not. A higher noise-free threshold
cannot separate them: cubic true up to 19.4, eps 0.1 false from 12.7. At this candidate accuracy (4-15 deg) the test
cannot tell "true but inexact" from "false but near".
eps 0.1: correctly 0 accepted everywhere (but cubic also mostly 0, so not yet evidence of discrimination).
g0 at 1% works best: true candidates R 0.99-1.09, wrong ones 1.9-20.
Next proposed: trainable candidate coefficients (option b): with the support fixed to the cleaned components, the
PDE terms alone force exact ratios (b = 2a, c = -a for scaling), so a true candidate should become exact (R -> pilot
0.05-0.15), while for eps 0.1 the source term cannot follow (R should stay high).

## 12. Learnable candidate coefficients + drift limit (Mac test, 2026-11-26/27, noise-free, one data draw each)
Code: pinn.sym_general.LearnableGen (non-zero components of the cleaned/sparsified candidate trained with the model,
renormalised every step); sym_loop --prep clean|sparse --learn --max-drift 10 (reject if the trained vector moved
> 10 deg: it was replaced, not corrected) + duplicate check after training. Chains run before the drift rule was
added were re-evaluated with it from their logs.
| chain | accepted (new rules) | what |
|---|---|---|
| cubic k0, clean | 1 | exact scaling (res 0.000, drift 0.5 deg, R 0.042; was R 19.4 without learning) |
| cubic k0, sparse | 0 | rotation put a wrong vector first; scaling only reached by a 41 deg drift (rejected) |
| eps 0.1 k1, clean | 0 | candidate trained to EXACT scaling (drift 1.7 deg) -> R 2325 (was 12.7) |
| eps 0.1 k1, sparse | 0 | R 49268 / 2057 |
| g0 k0, clean | 2 | a Gal./proj. mixture + exact scaling; final g_hat = 0, nu err 0.005% (base 0.136%) |
| g0 k0, sparse | 3 | exact scaling, exact Galilean, exact projective (res 0.000 each; drift 2.5, 9.4, 0.0 deg); final g_hat = 0, nu err 0.002% |
Key point: refining the candidate removes the overlap between "true but inexact" and "false but near": the true
candidate becomes exact and fits (R 0.04), the false one becomes exact scaling and cannot fit the +0.1u term (R 2325).
Drift: good corrections 0.0-9.4 deg, replacements 12-90 deg; the 10 deg limit is a choice (9.4 and 12.5 are close).
Clean is better for cubic, sparse for g0 (mixtures). Open: noise (1%), all draws, choice/union of clean and sparse.

## 13. Full run, tier 1 (ubuntu, 2026-11-26/27): poly, N 1000, noise 0 and 1%, k 0-2, learnable coefficients, drift 10 deg
(python -m experiments.loop_eval --arm poly --N 1000; 48 chains, no crashes)
| noise | prep | cubic acc (exp 1) | g0 acc (exp 3), all found | eps 0.1 false acc | eps 0.03 acc | err_g cubic | err_g g0 | nu err % cubic / g0 |
|---|---|---|---|---|---|---|---|---|
| 0 | clean | 1,1,1 | 3,3,2 (2/3) | 0/3 | 0,0,0 | 0.0228 -> 0.0024 | 0.0214 -> 0.0000 | 0.023->0.028 / 0.148->0.007 |
| 0 | sparse | 0,1,1 | 3,0,3 (2/3) | 0/3 | 0,0,0 | 0.0228 -> 0.0042 | 0.0214 -> 0.0000 | 0.023->0.025 / 0.148->0.026 |
| 1 | clean | 1,0,1 | 3,2,3 (2/3) | 0/3 | 0,0,0 | 0.0325 -> 0.0054 | 0.0201 -> 0.0001 | 0.423->0.243 / 0.361->0.126 |
| 1 | sparse | 0,0,1 | 3,3,2 (2/3) | 0/3 | 0,0,0 | 0.0325 -> 0.0325 | 0.0201 -> 0.0000 | 0.423->0.283 / 0.361->0.103 |
- No false acceptance in any of the 24 eps chains (eps 0.1 AND eps 0.03: the old SVD-gap test could not resolve 0.03).
- Clean + learn: cubic scaling found in 5/6 draws; g0 complete in 4/6 (the others 2 of 3). err_g 6-10x smaller
  for cubic, g0 g_hat -> 0; nu error smaller except cubic noise-free (already 0.02%).
- Sparse is not better overall (cubic worse; g0 k1 noise-free 0 accepted). Clean + learn is the default from here.
- To inspect: the misses (cubic s1 k1 clean, g0 s0 k2 clean, g0 s0 k1 sparse).

## 14. Future experiments (user, 2026-11-27): other PDEs
Planned for later (not started): (1) reaction-diffusion u_t = nu u_xx + g(u): g = -u^3 (scaling x d/dx + 2t d/dt - u d/du,
fixed only by g, no u u_x term -> tests co-adaptation of learnable coefficients and g_hat), eps control g = -u^3 + 0.1u,
optional heat equation g = 0 (many symmetries); (2) Fisher-KPP u_t = nu u_xx + u(1 - u): only d/dx, d/dt -> pure
false-positive test (loop should accept nothing). Needs: solver without u u_x, new criterion columns, PINN residual
form, true symmetries for evaluation. Run small tests on the Mac.

## 15. Full evaluation N 1000 + N 200, drift limit, paired test (2026-11-27 .. 29)
Runs: run_full.sh tiers 1-4 on ubuntu (poly + MLP, N 1000 and 200, noise 0/1/3 %, k 0-2, clean and sparse, learnable
coefficients, drift limit 10 deg: 288 chains, no crashes); run_nodrift.sh on the 14-core desktop (clean, N 1000,
noise 0/1/3, --max-drift 180 = off: 72 chains, baselines retrained there -> compare counts, not exact errors).
Tier 5 (N 50): 15.7. Report: notes/report/acceptance_report.pdf (make_acceptance_report.py).

### 15.1 Results with the logged rule (clean + learn, final model; tables: experiments.loop_eval)
| N | arm | cubic found | g0 all 3 found | eps 0.1 false | eps 0.03 false |
|---|---|---|---|---|---|
| 1000 | poly | 8/9 | 7/9 | 0/9 | 2/9 (all noise 3) |
| 1000 | MLP | 6/9 | 9/9 | 0/9 | 1/9 (noise 3) |
| 200 | poly | 7/9 | 6/9 | 0/9 | 1/9 (noise 3) + 1 spurious non-scaling vector |
| 200 | MLP | 3/9 | 9/9 | 0/9 | 2/9 (noise 3) |
- eps 0.1 never accepted (0/72 chains, both preps). eps 0.03 only at noise 3 %.
- err_g: g0 -> ~1e-4 everywhere (N 200 noise 3: 0.145 -> 0.0001); cubic poly N 1000 0.023 -> 0.002 (noise 0),
  0.068 -> 0.022 (noise 3). Pass 2 often completes g0 (e.g. poly N 200 noise 0: 1/3 after pass 1 -> 3/3).
- Clean vs sparse: cubic 14/18 vs 6/18 (N 1000), 10/18 vs 4/18 (N 200); g0 equal. Sparse is never better -> dropped
  (report it as "LieNLSD-style sparsification, tested, no gain here").

### 15.2 Drift limit
- Offline (experiments.reeval_drift, pass 1 only, lower bounds): every clean miss is a drift rejection.
- Real runs without the limit (desktop, N 1000, clean): cubic 18/18, g0 18/18, eps 0.1 0/18, eps 0.03 4/18 (noise 3)
  vs the 10 deg limit 14/18, 16/18, 0/18, 3/18. The limit's only useful effect (blocking some eps 0.03 at noise 3)
  is taken over by the paired test (15.4).

### 15.3 Failure found: R <= 1.1 is too lenient at high noise
Chain cubic_e003_N200_s3_k0_poly (clean and sparse): pass 1 accepts scaling (R 1.067), pass 2 a Galilean/projective
mixture (R 1.100) -> together they force g_hat ~ 0 (c3 -0.94 -> -0.006), nu err 1.2 % -> 6.9 %, R_clean 3.0.
Reason: E = sigma^2 + model error; when the noise term dominates, R = E_v/E_B -> 1 for every model. In addition the
held-out window t > 1.5 has little signal (u has decayed, u^3 small).
Not adopted: a denoising step (the PINN already is the smoother; smoothing biases nu and g; mixes held-out and training
points; adds no information) and R' = (E_v - s^2)/(E_B - s^2) (needs the noise level; unstable when E_B ~ s^2).

### 15.4 Paired test on the held-out points (experiments.reeval_paired, offline, candidate level)
d_i = (u_v - u_obs)^2 - (u_B - u_obs)^2 at each held-out point; the noise variance cancels in mean(d).
One-sided t-test t = mean(d) / (std(d)/sqrt(n)), reject if p < 0.05; block bootstrap (8 x-blocks) as a check.
| data | true candidates lost (t / boot) | false candidates caught (t / boot) | false ACCEPTED caught (t) |
|---|---|---|---|
| N 1000, 10 deg (ubuntu) | 0/205 / 0 | 12/12 / 10 | 5/5 |
| N 1000, no drift limit (desktop) | 1/102 / 1 | 8/8 / 6 | 4/4 |
| N 200, 10 deg (ubuntu) | 8/199 / 5 | 0/15 / 0 | 0/8 |
- N 1000: catches every false acceptance and loses (almost) no true symmetry -> the eps 0.03 acceptances at noise 3 %
  are NOT a detection limit there; R alone was not sharp enough.
- N 200, noise 3: catches nothing; 3 false candidates even have R < 1. With ~52 late-time held-out points per draw the
  information is not in the data -> the next lever is the held-out split, not the test.
- Held-out size per draw ~26 % of N: ~260 (N 1000), ~52 (N 200), ~13 (N 50).

### 15.5 Proposed acceptance rule (to confirm in real runs, in the rewrite)
accept v  <=>  R <= 1.1  AND  paired one-sided t-test p >= 0.05  AND  not a duplicate;  no drift limit; clean + learn.
alpha 0.05 is the standard value, fixed before seeing results. Post-hoc and candidate-level so far: the loop path
changes with the rule, so final numbers need real runs (rewrite: loop.py with rules as options).

### 15.6 Open
- nu gets worse while g improves at high noise / small N (e.g. cubic N 1000 noise 3 MLP 0.39 -> 0.99 %, N 200 noise 3
  0.84 -> 1.03 %). Hypothesis: the true symmetries hold for every nu, so L_sym carries no information on nu; its
  gradient on nu_hat only compensates errors of the network's derivatives (bias). Check planned (no training): noise
  floor from the 2 baseline seeds, per-draw sign, nu minimising L_sym alone. Possible fix: detach nu_hat in L_sym.
- Held-out split pilot (rewrite): time window t > 1.5 vs one whole held-out experiment (33 %, includes the large early
  amplitudes) vs random points, on N 200/50, noise 3, cubic and eps 0.03.
- Tier 5 (N 50): done, see 15.7.

### 15.7 Tier 5, N 50 (ubuntu, 144 chains, logged rule, 2026-11-30): the held-out test stops working
Held-out points per draw: 9-15.
| data | clean poly (noise 0/1/3) | clean MLP (noise 0/1/3) |
|---|---|---|
| cubic found | 1/3, 3/3, 1/3 | 1/3, 2/3, 1/3 |
| g0 all 3 found | 2/3, 0/3, 2/3 | 0/3, 2/3, 2/3 |
| eps 0.1 false | 0, 0, 1/3 | 0, 0, 2/3 |
| eps 0.03 false | 0, 1/3, 2/3 | 0, 0, 1/3 |
- First false acceptances on eps 0.1 (0/72 at N 1000 + 200). Noise 0: no false acceptance anywhere.
- Cubic also gets false extra vectors next to scaling. Cubic noise 3 MLP clean: err_g 0.44 -> 0.996, nu 8.3 -> 20 %
  (same mechanism as 15.3: a Galilean/projective mixture forces g_hat ~ 0).
- g0 still gains: err_g 0.34 -> 0.001 at noise 3 (poly and MLP), nu 0.59 -> 0.17 % (poly noise 0).
- Paired test (reeval_paired --N 50): 169 true candidates with R <= 1.1, 0 lost; 110 false, 0 caught; 32 false
  acceptances in the logs, 0 caught. Almost all false candidates have R < 1 and t < 0 (e.g. eps 0.1 noise 3 k0 poly:
  R 0.733, t -4.49): they predict the held-out points BETTER than the baseline. Cubic noise 3 k2 MLP: true and
  false candidates all R ~ 0.3.
- Without the drift limit (reeval_drift, pass 1): more true symmetries (cubic noise 3: 3/3) but eps false
  acceptances 2/3-3/3 in most noise-3 cells. The limit only helped by blocking candidates in general.
Interpretation (bias-variance): with 50 points the baseline overfits; any constraint on g_hat lowers its variance,
including a false one, and that gain is larger than the bias the false constraint adds. R < 1 then means "this
constraint regularises", not "this constraint is true". No threshold on R and no paired test against the same
unregularised baseline can fix this. Probably the same effect, weaker, behind the false R < 1 candidates at N 200.
Possible checks (not approved, not urgent): placebo control (random generator vector instead of the SVD proposal:
does it also reach R ~ 0.7?); a baseline regularised as strongly (weight decay) as reference; agreement of the
accepted vectors across draws k0-k2 (offline).

### 15.8 Scope decision (user, 2026-11-30)
"Sparse" in the literature means sparse relative to the full grid: PINN-SR's Burgers test uses 10 sensors x 101
time steps ~ 1010 points (3.19 % of the solution), noise up to 10 %. So:
- Main regime of the thesis: N 1000 (comparable to the literature), N 200 as the "scarcer than usual" point.
- N 50 = a short "limits of the method" section (15.7, with the bias-variance explanation). No more tuning of the
  rule for N 50; the placebo control may be run later only to explain the limit.
- PINN-SR comparison (proposal, choices still open: when, which variants, extra g data set): in their regime,
  N 1000 (+ 200), add noise 10 %, scattered points and a sensor layout at the same N; N 50 at most at one noise
  level, to see whether PINN-SR breaks there too.

## 16. Reaction-diffusion and other g: pilot (rewrite `symloop/`, ubuntu, 2026-12-03)
Equations and data: `symloop/equations/reaction_diffusion.py` (u_t = nu u_xx + g(u)) next to Burgers; `data.py` SOURCES =
(equation, g, initial condition); "positive" IC u0 = 0.5 + s/3 in [0, 1] for g that blow up for u < 0 (Fisher, -u^2).
Choice of g (user + me, 2026-12-03): exact symmetries in the 30-field basis computed with basis.py for 10 g in both
equations. Burgers: only g = 0 (5), -u^3 (3) and a constant g (4, scaling deformed by t, t^2 terms) have more than the
translations; -u, -u^2, -u^5, u - u^2, u - u^3, e^u: translations only (for g = -u the extra symmetries contain e^-t,
outside the polynomial basis). RD: g = -u^n has x d/dx + 2t d/dt - 2/(n-1) u d/du (the u-weight is fixed ONLY by g);
g = +-e^u has x d/dx + 2t d/dt - 2 d/du (a shift in u); Fisher, Allen-Cahn: translations only; heat / constant g: 8.

Pilot (runs/pilot9.sh, configs/pilot9_*.json): N 1000, noise 1 %, k 0, default rule (R <= 1.1 AND paired test, no drift
limit, clean + learn), one chain each.
| chain | expected | result | distance of the accepted vector to the named generators |
|---|---|---|---|
| rd_cubic poly | scaling, weight -1 | accepted (R 1.005, p 0.40); c3 -1.149 -> -0.98 | -1: 0.000, -1/2: 0.066, -2: 0.128 |
| rd_u2 poly | weight -2 | accepted (R 0.988, p 0.59); c2 -0.73 -> -0.93, c3 c4 still ~ +-0.2 | -2: 0.028, -1: 0.281 |
| rd_u5 poly | weight -1/2 | accepted the WEIGHT -1 generator (R 0.974, p 0.64); g_hat -> -0.28 u^3 | -1: 0.000, -1/2: 0.033 |
| rd_exp poly / MLP | u-shift | baselines unusable (nu err 179 % / 16 %), nothing accepted | invalid test (below) |
| rd_cubic_e01 | nothing | scaling proposed first, rejected (R 7.6, p 4e-34) | |
| fisher | nothing | 2 rejected (R 17.6, 143) | |
| burgers_u2 | nothing | 2 rejected (R 162, 190) | |
- Controls: 3/3 correct. Weights -1 and -2 found.
- rd_u5 (limitation, not a bug): |u| < 0.8, so u^5 is small; the baseline g_hat is already mostly cubic (c3 -0.39,
  c5 0.18); the SVD proposes the scaling that fits it (weight -1, drift 1 deg), training makes g_hat cubic and the
  held-out error does not object (R 0.974, paired p 0.64). In scaled coordinates the weight -1 and -1/2 generators are
  only 0.033 apart (below the duplicate threshold 0.05). The loop recovers a symmetry only as precisely as the data
  identify g. `true_found` (threshold 0.1) reports scaling_u5 = True: too coarse when named generators are close ->
  analysis should report the NEAREST named generator.
- rd_exp is an invalid test (my error when proposing it): both g models have g_hat(0) = 0 exactly (PolyG has no
  constant, MLPG = net(u) - net(0)), but -e^u has g(0) = -1. 1 - e^u has g(0) = 0 but breaks the u-shift symmetry.
- nu_hat got slightly worse in the accepted RD chains (rd_cubic 0.03 -> 0.37 %, rd_u2 0.17 -> 0.78 %, rd_u5 0.64 -> 1.1 %)
  while g_hat moved toward the truth; in Burgers nu_hat always improved. Possibly related to 15.6 (nu detach).
- Single chains: a pilot, not rates.
Open (not decided): drop e^u, or add a g_hat arm with a constant term (model change; check its effect on the Burgers
g0 symmetries first); nearest-generator evaluation in analysis/; extend RD to k 0-2 and noise 0/1/3 % like the Burgers
tiers; later candidates: Burgers with constant g (deformed scaling), linear g (symmetries outside the basis), heat.
Decided (user, 2026-12-03): add g_hat arms with a free constant, "poly0" (c0..c5) and "MLP0" (net(u), no - net(0));
"poly" / "MLP" unchanged (same weights, same outputs). New data sets: burgers_const (g = 0.5; Galilean + scaling deformed
by t, t^2 terms), burgers_lin (g = -u; only translations in the basis), rd_lin (g = -u; u d/du, heat Galilean,
x d/dx + 2t d/dt - 2t u d/du), heat (g = 0; 8 in the basis). All TRUE tables checked against the exact null space.
Linear g decays fast (std of u 0.038 at t = 1.5): weak held-out signal. Pilot 10: runs/pilot10.sh (8 chains, incl. rd_exp
with poly0 / MLP0 and cubic, g0 with poly0 as a sanity check of the new arm).

Pilot 10 results (ubuntu, 2026-12-03, runs/pilot10.sh; copied to results/Untitled/): default rule, N 1000, noise 1 %, k 0.
| chain | true non-trivial | accepted / found (distance of the true generator to the final span) | g_hat final | nu err base -> final |
|---|---|---|---|---|
| cubic poly0 | scaling | scaling (0.000); Galilean rejected (R 11.4) | c0 0.000, c3 -1.002 | 0.30 -> 0.15 % |
| g0 poly0 | Gal, scal, proj | all 3 (0.000 each) | all c ~ 0 | 0.28 -> 0.11 % |
| burgers_const poly0 | Gal, scaling_const | both (0.004, 0.007); plain scaling NOT in span (0.79) | c0 0.4987, rest ~ 0 | 0.51 -> 0.52 % |
| burgers_lin poly | none in basis | nothing (R 221, 200) | | 0.14 % |
| rd_lin poly | u_scale, galilean_heat, scaling_lin | all 3 (0.000, 0.000, 0.002) | c1 -1.000, rest ~ 0 | 0.22 -> 0.11 % |
| heat poly | 6 | 5: scaling_heat, u_scale 0.029, u_shift 0.008, sup_x 0.002, galilean_heat 0.002; sup_x2 missed (1.0) | all c ~ 0 | 0.21 -> 0.02 % |
| rd_exp poly0 | scaling_exp (u-shift) | nothing (R 8.4, 1.36); baseline now fine (nu 0.0999, g_hat ~ Taylor of -e^u) | | 0.11 % |
| rd_exp MLP0 | scaling_exp | 1 vector, 0.325 from scaling_exp (not the symmetry) | | 0.20 -> 0.25 % |
- The free constant (poly0) changes nothing on cubic / g0 (c0 learned as 0) and makes burgers_const work, including the
  DEFORMED scaling (t, t^2 terms) and the rejection of the plain one.
- heat stopped at "max_passes reached" while still accepting (3 in pass 2): sup_x2 may only be missing because of
  max_passes 2. A heat candidate that ended exactly on u d/du was rejected (R 209, nu_hat 0.033, drift 86 deg) although
  u d/du is true; u_scale is in the final span anyway (via other accepted vectors). One candidate was rejected by the
  paired test only (R 1.044, p 0.017).
- rd_exp fails with both arms although the baselines are good: the u-shift symmetry needs g(u + a) = e^a g(u) exactly;
  a degree-5 polynomial or an MLP only approximates e^u on the data range, so the symmetry is only approximate for
  g_hat (same family of limitation as rd_u5: the loop recovers what g_hat identifies).
- nu_hat improves in 4 of the accepting chains (heat 10x), unchanged in burgers_const, slightly worse in rd_exp MLP0.

Oracle vs loop (Mac, 2026-12-04; compare/oracle.py = our loss with the TRUE non-trivial generators, fixed; same
baselines as the pilot chains). rhs_err / g_err / nu err from compare/evaluate.py; one data draw each.
| data (arm) | rhs base / loop / oracle | g_err base / loop / oracle | nu err % base / loop / oracle | loop found |
|---|---|---|---|---|
| cubic (poly, repro) | 0.0059 / 0.0016 / 0.0016 | 1.3e-3 / 8e-5 / 8e-5 | 0.38 / 0.17 / 0.17 | all |
| g0 (poly0) | 0.0067 / 0.0010 / 0.0009 | 1.4e-3 / 1.2e-5 / 4.1e-6 | 0.28 / 0.11 / 0.11 | all |
| heat (poly) | 0.0017 / 0.0002 / 0.0001 | 3.6e-4 / 3.7e-9 / 2.8e-9 | 0.21 / 0.02 / 0.01 | 5 of 6 |
| rd_lin (poly) | 0.0059 / 0.0005 / 0.00004 | 1.6e-3 / 5.0e-6 / 2.8e-6 | 0.22 / 0.11 / 0.00 | all |
| rd_cubic (poly) | 0.0184 / 0.0029 / 0.0012 | 3.3e-3 / 6.8e-4 / 2.5e-4 | 0.03 / 0.37 / 0.18 | all |
| burgers_const (poly0) | 0.0080 / 0.0025 / 0.0006 | 4.6e-3 / 1.6e-3 / 5.6e-5 | 0.51 / 0.52 / 0.19 | all |
| rd_u2 (poly) | 0.0029 / 0.0031 / 0.0004 | 4.4e-4 / 6.2e-4 / 3.6e-6 | 0.17 / 0.78 / 0.18 | found (dist 0.028) |
| rd_u5 (poly) | 0.0320 / 0.0389 / 0.0198 | 5.5e-3 / 6.3e-3 / 3.8e-3 | 0.64 / 1.12 / 0.97 | wrong weight (-1) |
| rd_exp (poly0) | 0.0103 / 0.0103 / 0.0008 | 6.5e-3 / 6.5e-3 / 3.9e-4 | 0.11 / 0.11 / 0.30 | missed |
| rd_exp (MLP0) | 0.0081 / 0.0055 / 0.0008 | 5.1e-3 / 3.4e-3 / 4.1e-4 | 0.20 / 0.25 / 0.30 | missed |
- Loop = oracle (within ~2x) on cubic, g0, heat (despite the missed 6th generator), rd_lin.
- Found but not as good as the oracle: rd_cubic (2.4x), burgers_const (4x), and rd_u2 (7x: the loop's final model is no
  better than the baseline although the accepted vector is only 0.028 from the true one). Finding the right direction is
  not enough: the accepted (learned, cleaned) vector must be precise. Candidate improvement: refine / snap the accepted
  generators before the combined training (not tested).
- Misses cost a lot where the oracle helps a lot: rd_exp (oracle 12x better than baseline even though no g_hat can be
  exactly e^u); rd_u5: even the oracle helps only 1.6x (u^5 weakly identified by the data).
- nu_hat is not always better with the exact symmetry (rd_cubic, rd_exp): the symmetry fixes g_hat's form; nu and g
  trade off in the fit.

rd_exp diagnosis (2026-12-04): why the loop misses the u-shift (x d/dx + 2t d/dt - 2 d/du, needs g' = g)
- On the BASELINE model the true u-shift is not a near-symmetry: |A_n w|/sqrt(n) = 0.046 (poly0) / 0.029 (MLP0), worse
  than the first 7-8 SVD candidates (0.003 ... 0.039). It is spread over several candidates (largest |cos| 0.69 with
  candidate 3); even the span of the first 4 candidates is 0.53 away. poly0: candidates 1.1 and 1.2 unrelated (start
  distance 0.99, 0.98), both rejected (R 8.4, 1.36) -> max_rej 2 ends the pass; the u-shift is never tested.
  MLP0: candidate 1.2 partly aligned (start 0.55), accepted, ends 0.33 away (not the symmetry).
- Cause: g_hat is wrong where the data are thin. Large u exists only at the start (-e^u pulls u down): of 740 training
  observations only 8 have u > 0.3, all at t <= 0.15; 1.1 % of the (t, x) grid of experiment 0 has u > 0.3 (u max 0.65).
  Relative error of g_hat vs -e^u over the true solution's u values:
  | | overall | u < -0.45 (75 %) | -0.45..0.05 (21 %) | 0.05..0.3 (3.4 %) | 0.3..0.55 (1 %) | > 0.55 (0.1 %) |
  |---|---|---|---|---|---|---|
  | baseline poly0 | 1.08 % | 0.60 % | 0.51 % | 0.52 % | 2.6 % | 6.6 % |
  | baseline MLP0 | 0.85 % | 0.25 % | 0.40 % | 0.50 % | 2.0 % | 5.7 % |
  | oracle poly0 | 0.06 % | 0.06 % | 0.06 % | 0.06 % | 0.06 % | 0.07 % |
  | oracle MLP0 | 0.07 % | 0.07 % | 0.07 % | 0.07 % | 0.07 % | 0.14 % |
  g' - g of the baseline g_hat (should be 0): ~0.01-0.03 for u <= 0.05, 0.16 at u = 0.3, 0.44 at u = 0.55.
- The fit is not the problem: at the 8 large-u points the baseline already fits at the noise level (RMS 0.0042 vs noise
  std 0.0035; 0.0034 at the other points). 8 early points cannot pin g at large u; more fitting = fitting noise.
  A longer T does not help either (it adds small-u data and, at fixed N, halves the early points).
- Circularity: the SVD proposes only directions the CURRENT g_hat nearly satisfies. Here g_hat is wrong exactly where
  the symmetry links large u to small u, so the true symmetry looks violated and is never proposed, although enforcing
  it fixes g_hat (oracle: relative error 1.1 % -> 0.06 %, uniform over u; rhs_err 12x lower).
- Possible remedies (not tested): more observations at early times; several experiments (initial conditions) in one
  training; weighting the criterion by data density. Recorded as a limitation of the method.

## 17. Acceptance rule: the frozen-equation refit test (offline check, Mac, 2026-12-07)
Motivation. The current rule (R <= 1.1 and the paired test, both on the held-out points) judges the candidate's NETWORK.
The baselines already fit the data at the noise level (cubic 1 %: noise variance 4.1e-6, held-out error 3.9e-6 base /
3.7e-6 loop, while rhs_err improves 3.7x), so the held-out error barely moves, and a symmetry penalty can make u_hat
better while the law gets worse (kdv_cubic, N 50 in 15.7, 10 % noise). Across all 143 logged candidates R never
rejected anything the paired test would have kept (0 cases; the paired test alone rejected 5), so R is redundant.
Proposal (user wants 1-2 conditions, no solver: real data have unknown boundary conditions):
- Freeze the law of the candidate V (g_hat, nu_hat) and of the baseline B. For each, retrain ONLY the solution network
  on the training points with data + lam * PDE loss (no symmetry loss), L-BFGS 2000 iterations, same collocation points.
  "own" start: each refit starts from its own trained network; "common": both from B's network.
- Squared errors against the noisy observations at ALL points (training + held-out: fair, because both refits have
  exactly the same freedom; only the law differs); one-sided paired t-test of "V is worse"; accept if p >= 0.05.
- Big picture: the symmetry PROPOSES a law; the refit JUDGES the law alone (u_hat is a nuisance fitted for each law,
  as in a profile likelihood), not the side effect of the penalty on u_hat.
Check: notes/refit_check/ (refit_check.py, run_all.sh, all.jsonl): 39 logged candidates from 13 chains (sensors 1 %,
sensors 10 % late k0-2, 10 % random k0-2, pilot 9 rd_cubic / rd_cubic_e01 / rd_u5, KdV pilot), no new loop training;
~30 s per refit (Burgers/RD), ~70 s (KdV). Ground truth: the candidate's law is better than B's (rhs_err_V < rhs_err_B).
Wrong decisions out of 38 (kdv_const 2.1 left out: marginally better than B, rejected by every rule):
| rule | wrong | which |
|---|---|---|
| current (R <= 1.1 + paired on held-out) | 11 | 7 false acceptances at 10 % noise, rd_u5 wrong weight, true scaling rejected (10 % random k0), kdv_cubic 1.1 and 1.3 |
| refit, own start, paired on all points | 4 | kdv_cubic 1.1 / 1.3 / 1.4 (ratio 1.005, p 0.44 for 1.1), 10 % late k1 1.3 (p 0.054) |
| refit, common start | 3 | kdv_cubic 1.3 / 1.4, TRUE rd_cubic scaling rejected (p 0.006) |
- Fixed by the refit: false Galilean/projective candidates at 10 % noise p 0.014-0.035 (current p 0.17-0.26); the true
  scaling of 10 % random k0 accepted (p 0.115; current 0.0065); rd_u5 weight -1 rejected (p 0.037; its rhs_err 0.039 vs
  0.032). All true symmetries stay accepted (cubic, rd_cubic, kdv_g0 x3, kdv_const x2, the scaling in every 10 % draw).
- The gain comes from testing on all ~1000 points: on the held-out points only, the refit gives the same p as now.
- kdv_cubic is not fixed: the false law fits only 0.5 % worse; rhs_err 0.034 vs 0.023 is inside the noise. Common start
  rejects 1.1 (p 0.038) but its bias toward B's law also rejects the true rd_cubic scaling -> prefer own start.
- One draw per chain, decisive candidates selected: an indication, not a rate.
Proposed rule (not implemented, needs OK): one condition = refit (own start) + paired test on all observations,
p >= 0.05; replaces R <= 1.1 and the held-out paired test. The duplicate check stays as bookkeeping.
Limitation to state: two laws whose solutions differ by less than the noise cannot be told apart by any test on the data.
