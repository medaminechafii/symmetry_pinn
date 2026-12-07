#!/bin/bash
# Final experiments (notes/final_experiments.md; job lists and runner in runs/final.py).
# Runs the jobs of one or more blocks as ONE queue, longest jobs first, <parallel> jobs at a time, one thread each.
# Split between the two machines (~24 h each by the estimates of `python3 runs/final.py hours ...`):
#   14-core machine:  nohup bash runs/final.sh 14 A B C > logs/final_ABC.out 2>&1 &     (~333 core-h)
#   ubuntu (8 cores): nohup bash runs/final.sh 8 mlp kdv > logs/final_mlp_kdv.out 2>&1 &  (~189 core-h)
# Blocks: A Burgers grid (poly), B other equations, C comparison, mlp MLP0 + UPINN, kdv KdV.
# Each job writes logs/final_<block>/<job>.log (ending "elapsed <s> s", or FAILED with the traceback); this script's
# output has one line per finished job. Results: results/final_<block>/ -- copy all five folders to one machine for
# the analysis. Progress at any time:   python3 runs/final.py status A B C
# Run from anywhere on branch loop, venv active.
cd "$(dirname "$0")/.."
P=$1; shift
[[ "$P" =~ ^[0-9]+$ && $# -gt 0 ]] || { echo "usage: bash runs/final.sh <parallel jobs> <block> [<block> ...]"; exit 1; }
export OMP_NUM_THREADS=1
mkdir -p logs
python3 runs/final.py data "$@" || exit 1
python3 runs/final.py hours "$@"
echo "start blocks $*: $(python3 runs/final.py list "$@" | wc -l) jobs, $P at a time, $(date)"
python3 runs/final.py list "$@" | xargs -P "$P" -n 1 python3 runs/final.py run
echo "finished $(date)"
python3 runs/final.py status "$@"
