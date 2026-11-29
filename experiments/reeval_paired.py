"""Offline check of a PAIRED test on the held-out points (POST-HOC, no training): would it catch the candidates that
passed R <= 1.1 although they are not symmetries, and how many true symmetries would it cost?

For every trained candidate of every finished *_lg chain, the saved baseline B (best seed) and candidate model are
loaded and evaluated on the held-out points (t > holdout) of their data draw:
    d_i = (u_v(x_i,t_i) - u_obs_i)^2 - (u_B(x_i,t_i) - u_obs_i)^2        (how much worse the candidate is at point i)
The noise variance cancels in the mean of d (both models are compared with the same noisy values); what is left is
whether the candidate's model is really worse.  One-sided tests of "mean(d) > 0" (candidate significantly worse):
    t-test      t = mean(d) / (std(d)/sqrt(n)),  p from Student's t with n-1 degrees of freedom (assumes independent d_i)
    block boot  resample 8 x-blocks of the held-out points (neighbouring errors are correlated), p = fraction of
                resampled means <= 0
Proposed rule: accept only if R <= 1 + delta AND the candidate is not significantly worse (p >= alpha).

Each candidate is classified with the truth (analysis only): TRUE if its trained vector lies in
span{d/dx, d/dt, true generators of the data set} (distance < 0.1; cubic: scaling, g0: scaling/Galilean/projective,
eps data: none), otherwise FALSE.  Only candidates with R <= 1 + delta matter (the others are rejected anyway);
the drift limit is ignored here, so the counts hold for both drift rules.
Limits: candidate level only (a changed decision would change what the loop does next); held-out sets are small
(about 26% of N per draw: ~260 points at N = 1000, ~52 at N = 200, ~13 at N = 50).

    python -m experiments.reeval_paired                  # all finished *_lg chains (with and without _md)
    python -m experiments.reeval_paired --N 200 --list   # also one line per R-passing candidate
"""
import argparse, json
from pathlib import Path
import numpy as np, torch
from scipy import stats
from pinn.surrogate import Surrogate, RESULTS, MODELS, DATA
from pinn.runs import stem, mu_of, wd_of
from discovery.fingerprint import KNOWN
from discovery.sym_loop import orth_basis, TRIVIAL
from experiments.loop_eval import PAT, PREP

TRUE = {"cubic": ["scaling"], "g0": ["scaling", "Galilean", "projective"]}


def dist_to_true(v, scale, name):
    """sin(angle) between a candidate (normalised coordinates) and span{d/dx, d/dt, true generators}."""
    vecs = [np.eye(30)[i] for i in TRIVIAL] + [KNOWN[g] * scale / np.linalg.norm(KNOWN[g] * scale)
                                               for g in TRUE.get(name, [])]
    K = orth_basis(vecs)
    v = np.asarray(v) / np.linalg.norm(v)
    return float(np.linalg.norm(v - K @ (K.T @ v)))


def predict(row, x, t):
    model = Surrogate(K=row.get("feat", 1)).double()
    model.load_state_dict(torch.load(MODELS / f"{stem(row)}.pt"))
    with torch.no_grad():
        return model(torch.tensor(x), torch.tensor(t)).numpy().ravel()


def paired(d, x, n_boot=4000, n_blocks=8, seed=0):
    n = len(d)
    t = float(d.mean() / (d.std(ddof=1) / np.sqrt(n))) if d.std() > 0 else float("inf")
    p_t = float(stats.t.sf(t, n - 1))
    edges = np.quantile(x, np.linspace(0, 1, n_blocks + 1))
    blk = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, n_blocks - 1)
    groups = [d[blk == b] for b in range(n_blocks) if (blk == b).any()]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        means[i] = np.concatenate([groups[j] for j in pick]).mean()
    return t, p_t, float((means <= 0).mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["poly", "MLP"])
    ap.add_argument("--N", type=int)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--list", action="store_true", help="one line per candidate with R <= 1 + delta")
    a = ap.parse_args()

    # metrics rows indexed by (gen file name or None, name, N, sig, k, seed, arm)
    rows = {}
    for l in open(RESULTS / "oracle" / "metrics.jsonl"):
        r = json.loads(l)
        if not r.get("learn_nu") or r.get("holdout") is None or r.get("steps", 4000) != 4000:
            continue
        gf = Path(r["gen_file"]).name if r.get("gen_file") else None
        if (gf is not None and not r.get("learn_gen")) or (gf is None and mu_of(r) > 0) or wd_of(r) > 0:
            continue                    # keep: baselines (no symmetry loss) and learnable-candidate runs
        rows[(gf, r["name"], r["N"], r["sig"], r["k"], r["seed"], r["g_model"])] = r    # last row wins

    out, missing, worst_check = [], 0, 0.0
    for f in sorted((RESULTS / "oracle" / "loop").glob("*_lg.jsonl")):
        m = PAT.match(f.stem)
        if not m or m["ad"] or (a.arm and m["arm"] != a.arm) or (a.N and int(m["N"]) != a.N):
            continue
        steps = [json.loads(l) for l in open(f)]
        if not any(s["step"] == "result" for s in steps):
            continue
        name, N, sig, k, arm = m["name"], int(m["N"]), int(m["sig"]), int(m["k"]), m["arm"]
        base = next(s for s in steps if s["step"] == "baseline")
        seed = base["best_seed"]
        rB = rows.get((None, name, N, sig, k, seed, arm))
        s = np.load(DATA / f"sparse_{name}_N{N}_s{sig}.npz")
        sel = s["exp_id"] == k
        xo, to, uo = s["x_obs"][sel], s["t_obs"][sel], s["u_obs"][sel]
        hold = to > float(m["ho"])
        xh, th, uh = xo[hold], to[hold], uo[hold]
        if rB is None or not (MODELS / f"{stem(rB)}.pt").exists():
            missing += 1
            continue
        eB = (predict(rB, xh, th) - uh) ** 2
        worst_check = max(worst_check, abs(eB.mean() / rB["err_hold"] - 1))
        scale = np.load(next((RESULTS / "oracle" / "gens").glob(f"L_{f.stem}_p1_c*.npz")))["scale"]
        for c in (s_ for s_ in steps if s_["step"] == "candidate"):
            if c["R"] > 1 + a.delta:
                continue
            r = rows.get((f"L_{f.stem}_p{c['p']}_c{c['j']}.npz", name, N, sig, k, seed, arm))
            if r is None or not (MODELS / f"{stem(r)}.pt").exists():
                missing += 1
                continue
            ev = (predict(r, xh, th) - uh) ** 2
            worst_check = max(worst_check, abs(ev.mean() / r["err_hold"] - 1))
            t, p_t, p_b = paired(ev - eB, xh)
            dist = dist_to_true(c["v_final"], scale, name)
            out.append(dict(chain=f.stem, arm=arm, N=N, sig=sig, prep=PREP(m["prep"]) + (" md" if m["md"] else ""),
                            name=name, k=k, p=c["p"], j=c["j"], R=c["R"], drift=c.get("drift_deg", 0.0),
                            logged="ACC" if c["accepted"] else (c.get("reason") or "-"), n=int(hold.sum()),
                            t=t, p_t=p_t, p_b=p_b, true=dist < 0.1, dist=dist))

    print(f"check: recomputed held-out errors match the logged ones within {100 * worst_check:.2g} %"
          + (f";  {missing} models/rows not found (skipped)" if missing else ""))
    if a.list:
        print(f"\n{'chain':52s} p j  {'R':>6s} {'drift':>5s} {'logged':8s} {'n':>4s} {'t':>6s} {'p_t':>6s} "
              f"{'p_boot':>6s} truth")
        for o in out:
            print(f"{o['chain']:52s} {o['p']} {o['j']}  {o['R']:6.3f} {o['drift']:5.1f} {o['logged']:8s} {o['n']:4d} "
                  f"{o['t']:6.2f} {o['p_t']:6.3f} {o['p_b']:6.3f} {'TRUE' if o['true'] else 'false'} ({o['dist']:.2f})")

    print(f"\ncandidates with R <= {1 + a.delta:g}: how many the paired test (alpha {a.alpha}) would reject")
    print(f"{'arm':4s} {'N':>4s} {'sig':>3s} | {'TRUE cand.':>10s} {'lost t':>7s} {'lost boot':>9s} | "
          f"{'FALSE cand.':>11s} {'caught t':>8s} {'caught boot':>11s}")
    for key in sorted({(o["arm"], o["N"], o["sig"]) for o in out}, key=lambda c: (c[0], -c[1], c[2])):
        g = [o for o in out if (o["arm"], o["N"], o["sig"]) == key]
        T = [o for o in g if o["true"]]; F = [o for o in g if not o["true"]]
        cnt = lambda L, kk: sum(o[kk] < a.alpha for o in L)
        print(f"{key[0]:4s} {key[1]:4d} {key[2]:3d} | {len(T):10d} {cnt(T, 'p_t'):7d} {cnt(T, 'p_b'):9d} | "
              f"{len(F):11d} {cnt(F, 'p_t'):8d} {cnt(F, 'p_b'):11d}")
    T = [o for o in out if o["true"]]; F = [o for o in out if not o["true"]]
    print(f"{'all':13s} | {len(T):10d} {sum(o['p_t'] < a.alpha for o in T):7d} {sum(o['p_b'] < a.alpha for o in T):9d}"
          f" | {len(F):11d} {sum(o['p_t'] < a.alpha for o in F):8d} {sum(o['p_b'] < a.alpha for o in F):11d}")
    acc_F = [o for o in F if o["logged"] == "ACC"]
    print(f"\nFALSE candidates that were ACCEPTED in the logged runs: {len(acc_F)}; "
          f"caught by t-test {sum(o['p_t'] < a.alpha for o in acc_F)}, by block bootstrap "
          f"{sum(o['p_b'] < a.alpha for o in acc_F)}")
    for o in acc_F:
        print(f"   {o['chain']} p{o['p']} c{o['j']}: R {o['R']:.3f}  t {o['t']:.2f}  p_t {o['p_t']:.3f}  "
              f"p_boot {o['p_b']:.3f}")
