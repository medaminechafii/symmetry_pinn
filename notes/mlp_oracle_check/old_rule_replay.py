"""Candidate level: what the OLD rule (R = E_v/E_B <= 1.1 AND held-out paired t-test p >= 0.05) would have decided on
every candidate the MLP0 chains trained, next to the refit decision that was taken. No training: stored models only.
Candidate level only (with the old rule the chains could have followed other paths)."""
import sys, json, glob, numpy as np
sys.path.insert(0, "/Users/mohamedaminechafii/research/symmetry-pinn"); sys.path.insert(0, "/Users/mohamedaminechafii/research/symmetry-pinn/experiments")
import final_eval as FE
from compare import evaluate as E
from symloop import train as T, data as D, candidates as C
from symloop.basis import generator_vector
from symloop.equations import EQUATIONS
from symloop.loop import held_out_sq_err, paired_test
exp = "final_mlp"
rows = []
for folder in sorted((T.RESULTS / exp).glob("loop_*")):
    lc = json.loads((folder / "loop_config.json").read_text()); base = T.Config(**lc["base"])
    eq = EQUATIONS[base.equation]()
    true = list(eq.true_symmetries(base.source)); nontriv = [n for n in true if n not in ("d/dx", "d/dt")]
    B, _ = FE.baseline_and_oracle(base, exp, nontriv)
    runs = FE.runs_of(base, exp)
    scale = next((np.array(c.scale) for c, m in runs if c.scale is not None), None)
    eB = held_out_sq_err(B, exp); mB = E.evaluate(E.ours(B, exp), B)
    for e in (json.loads(l) for l in open(folder / "log.jsonl")):
        if e["step"] != "candidate":
            continue
        W = np.array(e["v"]) / scale
        cand = [c for c, m in runs if c.W is not None and len(c.W) == 1 and c.learn_gen and c.seed == B.seed
                and np.allclose(np.array(c.W[0]) / np.linalg.norm(c.W[0]), W / np.linalg.norm(W), atol=1e-8)]
        if len(cand) != 1:
            print("no unique run for", folder.name, e["p"], e["j"], len(cand)); continue
        c = cand[0]
        p_hold = paired_test(held_out_sq_err(c, exp), eB)[0]
        old_ok = e["R"] <= 1.1 and p_hold >= 0.05
        dist = C.span_distance(np.array(e["v_final"]), [generator_vector(eq.GENERATORS[n]) * scale for n in true])
        m = E.evaluate(E.ours(c, exp), c)
        rows.append(dict(source=base.source, sig=base.sig_pct, k=base.k, p=e["p"], j=e["j"], true=dist < 0.1,
                         R=e["R"], p_hold=p_hold, old=old_ok, new=e["accepted"], rhs_B=mB["rhs_err"], rhs_v=m["rhs_err"],
                         nu_B=mB["nu_err"], nu_v=m["nu_err"]))
        r = rows[-1]
        print(f"{r['source']:13s} s{r['sig']:<2d} k{r['k']} c{r['p']}.{r['j']} {'TRUE ' if r['true'] else 'false'} | R {r['R']:.3f} p_hold {r['p_hold']:.3f} "
              f"-> old {'ACC' if r['old'] else 'rej'} / refit {'ACC' if r['new'] else 'rej'} | rhs_err base {r['rhs_B']:.4f} cand {r['rhs_v']:.4f} | nu_err {100*r['nu_B']:.2f} -> {100*r['nu_v']:.2f} %", flush=True)
json.dump(rows, open("/Users/mohamedaminechafii/research/symmetry-pinn/notes/mlp_oracle_check/old_rule_replay.json", "w"), indent=1)
