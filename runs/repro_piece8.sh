#!/bin/bash
# Piece 8 (reproduction test): the same 3 chains with the new code (symloop.loop) and the prototype (tag prototype-final).
# Both use the R-only rule without a drift limit, because the prototype has no paired test.
# Run from anywhere on branch loop, venv active:   bash runs/repro_piece8.sh
# The prototype runs in its own checkout of the tag (git worktree, created if missing), with its own results/,
# so nothing is reused from earlier runs: both codes train everything today.
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PROTO=${PROTO:-$ROOT/../symmetry-pinn-proto}
[ -d "$PROTO" ] || git worktree add --detach "$PROTO" prototype-final
[ -f data/sparse_cubic_N1000_s1.npz ] || python3 -m symloop.data
mkdir -p "$PROTO/data" logs/repro
[ -f "$PROTO/data/sparse_cubic_N1000_s1.npz" ] || cp data/*.npz "$PROTO/data/"
export OMP_NUM_THREADS=1
echo "start $(date)"
for name in cubic g0 cubic_e01; do
  python3 -m symloop.loop configs/repro_$name.json --experiment repro > logs/repro/new_$name.log 2>&1 &
  (cd "$PROTO" && python3 -m discovery.sym_loop --name $name --sig 1 --k 0 --prep clean --learn --max-drift 180 \
      --quiet) > logs/repro/proto_$name.log 2>&1 &
done
wait
echo "repro done $(date)"
