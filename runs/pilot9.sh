#!/bin/bash
# Piece 9 pilot: reaction-diffusion u_t = nu u_xx + g(u) with several g, plus Burgers with g = -u^2 (design notes section 14;
# symmetry table checked against basis.py on 2026-12-03, see notes/workspace_layout.md).
# 8 chains, default rule (R <= 1.1 AND paired test, no drift limit, clean + learn), N 1000, noise 1 %, k 0:
#   expect ONE scaling-type symmetry:  rd_cubic (u-weight -1), rd_u2 (-2), rd_u5 (-1/2), rd_exp (u-shift -2, poly and MLP)
#   expect NOTHING accepted:           rd_cubic_e01, fisher, burgers_u2
# Run from anywhere on branch loop, venv active:   nohup bash runs/pilot9.sh > logs/pilot9.out 2>&1 &
# Writes only the 7 new data sets (the stored Burgers files are left alone).
set -e
cd "$(dirname "$0")/.."
mkdir -p logs/pilot9
python3 -c "from symloop.data import save_all; save_all(names=('rd_cubic', 'rd_u2', 'rd_u5', 'rd_exp', 'rd_cubic_e01', 'fisher', 'burgers_u2'))"
export OMP_NUM_THREADS=1
echo "start $(date)"
for c in configs/pilot9_*.json; do
  n=$(basename "$c" .json)
  python3 -m symloop.loop "$c" --experiment pilot9 > "logs/pilot9/$n.log" 2>&1 &
done
wait
echo "pilot9 done $(date)"
