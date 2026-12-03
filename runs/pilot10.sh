#!/bin/bash
# Pilot 10 (design notes section 16): g_hat arms with a free constant (poly0 / MLP0) and the cases constant g, linear g, heat.
# 8 chains, default rule (R <= 1.1 AND paired test, no drift limit, clean + learn), N 1000, noise 1 %, k 0:
#   burgers_const poly0   expect Galilean + scaling_const (deformed scaling)
#   burgers_lin   poly    expect nothing in the basis (its other symmetries contain e^-t)
#   rd_lin        poly    expect u_scale, galilean_heat, scaling_lin
#   heat          poly    expect up to 6: scaling_heat, u_scale, u_shift, sup_x, sup_x2, galilean_heat
#   rd_exp        poly0 / MLP0   expect scaling_exp (u-shift); the pilot-9 test was invalid (g_hat(0) = 0)
#   cubic, g0     poly0   sanity: does the free constant change the known Burgers results?
# Run from anywhere on branch loop, venv active:   nohup bash runs/pilot10.sh > logs/pilot10.out 2>&1 &
set -e
cd "$(dirname "$0")/.."
mkdir -p logs/pilot10
python3 -c "from symloop.data import save_all; save_all(names=('burgers_const', 'burgers_lin', 'rd_lin', 'heat', 'rd_exp'))"
export OMP_NUM_THREADS=1
echo "start $(date)"
for c in configs/pilot10_*.json; do
  n=$(basename "$c" .json)
  python3 -m symloop.loop "$c" --experiment pilot10 > "logs/pilot10/$n.log" 2>&1 &
done
wait
echo "pilot10 done $(date)"
