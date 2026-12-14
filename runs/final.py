"""Final experiments (notes/final_experiments.md): job lists, data files and the runner for one job.
Frozen code only: every job calls symloop.loop.run_loop / compare.* with their defaults (refit rule).

Blocks (results/final_<block>/, logs/final_<block>/<job>.log):
    A     Burgers grid, arm poly: g0, cubic, cubic_e01, cubic_e003 x N 1000, 200 x noise 1, 10 % x scattered, sensors
          x k 0-2; each job = loop chain, then the oracle (reuses the chain's baselines)                  96 jobs
    mlp   arm MLP0: cubic, g0, burgers_const, rd_cubic, cubic_e01 x N 1000 scattered x noise 1, 10 % x k 0-2:
          loop chain + oracle, and UPINN on the same data                                              30 + 30 jobs
    B     other equations, N 1000, noise 1 %, scattered, k 0-2, loop chain + oracle                         33 jobs
    kdv   kdv_g0, kdv_const (poly0), kdv_cubic x k 0-2                                                       9 jobs
    C     comparison on g0, cubic x N 1000 x noise 1, 10 % x scattered, sensors x k 0-2: PINN-SR known backbone,
          DeePyMoD (known operator / whole RHS), LieNLSD; PINN-SR as published on k 0 only           96 + 8 jobs

    python runs/final.py list A B C    job names of these blocks in one queue, longest jobs first (EST_HOURS)
    python runs/final.py data A B C    write the missing sparse data files (run before the jobs)
    python runs/final.py run <job>     one job; output to logs/final_<block>/<job>.log, ends with "elapsed <s> s"
    python runs/final.py status A B C  done / failed / not finished, per block
    python runs/final.py hours A B C   estimated core-hours (EST_HOURS; rough, from the pilots)
Use runs/final.sh <parallel jobs> <block> [<block> ...] to run blocks as one queue (the split between the two machines
is in notes/final_experiments.md). Every job uses one thread.
"""
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from symloop import data as D                                                    # noqa: E402

KS = (0, 1, 2)
# (source, arm) of Block B: true symmetries first, then the controls
B_CASES = [("rd_cubic", "poly"), ("rd_u2", "poly"), ("rd_u5", "poly"), ("rd_exp", "poly0"), ("burgers_const", "poly0"),
           ("rd_lin", "poly"), ("heat", "poly"), ("rd_cubic_e01", "poly"), ("fisher", "poly"), ("burgers_u2", "poly"),
           ("burgers_lin", "poly")]
KDV_CASES = [("kdv_g0", "poly"), ("kdv_const", "poly0"), ("kdv_cubic", "poly")]
MLP_SOURCES = ("cubic", "g0", "burgers_const", "rd_cubic", "cubic_e01")
# rough single-thread hours per job kind (pilots / port checks), used to order the queue longest first
EST_HOURS = {("kdv", "chain"): 11, ("C", "pinn_sr_pub"): 9, ("C", "pinn_sr_kb"): 3.7, ("mlp", "upinn"): 1.5,
             ("mlp", "chain"): 1.5, ("mlp_mu01", "chain"): 1.5, ("A", "chain"): 1.2, ("B", "chain"): 1.2,
             ("C", "deepymod_ko"): 0.3, ("C", "deepymod"): 0.3, ("C", "lienlsd"): 0.1,
             ("C_rd", "pinn_sr_kb"): 3.7, ("C_rd", "deepymod_ko"): 0.3, ("C_rd", "deepymod"): 0.3, ("C_rd", "lienlsd"): 0.1}


def est(name):
    p = parse(name)
    return EST_HOURS[(p["block"], p["kind"])]


def job(block, kind, source, n, sig, layout, k, arm="poly"):
    """Job name: block.kind.source.N<n>.s<sig>.<layout>.k<k>.<arm> (no spaces, safe as a file name)."""
    return f"{block}.{kind}.{source}.N{n}.s{sig}.{layout}.k{k}.{arm}"


def parse(name):
    block, kind, source, n, sig, layout, k, arm = name.split(".")
    return dict(block=block, kind=kind, source=source, n=int(n[1:]), sig=int(sig[1:]), layout=layout, k=int(k[1:]),
                arm=arm)


def jobs(block):
    if block == "A":
        return [job("A", "chain", s, n, sig, lay, k) for s in ("g0", "cubic", "cubic_e01", "cubic_e003")
                for n in (1000, 200) for sig in (1, 10) for lay in ("scattered", "sensors") for k in KS]
    if block == "mlp":
        data = [(s, sig, k) for s in MLP_SOURCES for sig in (1, 10) for k in KS]
        return ([job("mlp", "upinn", s, 1000, sig, "scattered", k, "MLP0") for s, sig, k in data]
                + [job("mlp", "chain", s, 1000, sig, "scattered", k, "MLP0") for s, sig, k in data])
    if block == "mlp_mu01":
        data = [(s, sig, k) for s in MLP_SOURCES for sig in (1, 10) for k in KS]
        return [job("mlp_mu01", "chain", s, 1000, sig, "scattered", k, "MLP0") for s, sig, k in data]
    if block == "B":
        return [job("B", "chain", s, 1000, 1, "scattered", k, arm) for s, arm in B_CASES for k in KS]
    if block == "kdv":
        return [job("kdv", "chain", s, 1000, 1, "scattered", k, arm) for s, arm in KDV_CASES for k in KS]
    if block == "C":
        data = [(s, sig, lay, k) for s in ("g0", "cubic") for sig in (1, 10) for lay in ("scattered", "sensors")
                for k in KS]
        out = [job("C", "pinn_sr_pub", s, 1000, sig, lay, 0) for s, sig, lay, k in data if k == 0]
        for kind in ("pinn_sr_kb", "deepymod_ko", "deepymod", "lienlsd"):
            out += [job("C", kind, s, 1000, sig, lay, k) for s, sig, lay, k in data]
        return out
    if block == "C_rd":
        return [job("C_rd", kind, s, 1000, 1, "scattered", k)
                for s in ("rd_cubic", "rd_lin", "heat", "fisher")
                for kind in ("pinn_sr_kb", "deepymod_ko", "deepymod", "lienlsd") for k in KS]
    raise SystemExit(f"unknown block {block!r} (A, mlp, mlp_mu01, B, kdv, C, C_rd)")


def make_data(block):
    """Write every missing sparse file the block needs (deterministic, as symloop.data.save_all)."""
    from symloop.equations import EQUATIONS
    need = sorted({(p["source"], p["n"], p["sig"], p["layout"]) for p in map(parse, jobs(block))})
    for source, n, sig, layout in need:
        path = D.sparse_path(source, n, sig, layout)
        if path.exists():
            continue
        t, U = D.make_dense(source)            # as save_all (the stored dense files differ by ~1e-16 rounding)
        nu = EQUATIONS[D.SOURCES[source][0]]().nu_true
        np.savez(path, **D.make_sparse(t, U, n, sig, layout), nu=nu)
        print("wrote", path)


def run_job(name):
    p = parse(name)
    exp = f"final_{p['block']}"
    eq = D.SOURCES[p["source"]][0]
    common = dict(equation=eq, source=p["source"], n_obs=p["n"], sig_pct=p["sig"], layout=p["layout"], k=p["k"])
    kind = p["kind"]
    if kind == "chain":
        from compare.oracle import oracle
        from symloop.loop import LoopConfig, run_loop
        from symloop.train import Config
        base = Config(arm=p["arm"], **common)
        mu = 0.1 if p["block"] == "mlp_mu01" else 1.0
        print(json.dumps(run_loop(LoopConfig(base=base, mu=mu), exp), indent=1), flush=True)
        print(json.dumps(oracle(base, exp, mu=mu), indent=1))
    elif kind == "upinn":
        from compare.upinn import UConfig, run
        print(json.dumps(run(UConfig(**common), exp), indent=1))
    elif kind in ("pinn_sr_kb", "pinn_sr_pub"):
        from compare.pinn_sr import SRConfig, run
        extra = dict(known_backbone=True) if kind == "pinn_sr_kb" else dict(ado_lr=1e-3, ado_betas=(0.99, 0.9))
        print(json.dumps(run(SRConfig(**common, **extra), exp), indent=1))
    elif kind in ("deepymod", "deepymod_ko"):
        from compare.deepymod import DConfig, run
        print(json.dumps(run(DConfig(known_op=kind == "deepymod_ko", **common), exp), indent=1))
    elif kind == "lienlsd":
        from compare.lienlsd import LConfig, run
        print(json.dumps(run(LConfig(**common), exp), indent=1))
    else:
        raise ValueError(kind)


def log_path(name):
    return ROOT / "logs" / f"final_{parse(name)['block']}" / f"{name}.log"


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "list":
        print("\n".join(sorted([j for b in args for j in jobs(b)], key=est, reverse=True)))
    elif cmd == "data":
        for b in args:
            make_data(b)
    elif cmd == "hours":
        for b in args:
            print(f"{b}: {len(jobs(b))} jobs, ~{sum(map(est, jobs(b))):.0f} core-h")
    elif cmd == "status":
        for b in args:
            done, failed, rest = [], [], []
            for name in jobs(b):
                text = log_path(name).read_text() if log_path(name).exists() else ""
                (failed if "FAILED" in text else done if "elapsed" in text else rest).append(name)
            print(f"{b}: {len(done)} done, {len(failed)} failed, {len(rest)} not finished (running or waiting)")
            for name in failed:
                print("  FAILED", name)
    elif cmd == "run":
        arg = args[0]
        log = log_path(arg)
        log.parent.mkdir(parents=True, exist_ok=True)
        start = time.time()
        with open(log, "w") as f:
            sys.stdout = sys.stderr = f
            try:
                run_job(arg)
                ok = True
            except Exception:
                traceback.print_exc()
                print("FAILED")
                ok = False
            print(f"elapsed {time.time() - start:.0f} s", flush=True)
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
        print(f"{'done  ' if ok else 'FAILED'} {arg} ({(time.time() - start) / 60:.0f} min) {time.strftime('%H:%M')}",
              flush=True)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
