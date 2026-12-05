#!/bin/bash
# KdV pilot (notes/kdv_design.md): u_t = -u u_x - delta u_xxx + g(u), delta = 0.02. N 1000, noise 1 %, k 0, default rule.
#   kdv_g0    (poly)   expect Galilean + scaling (x d/dx + 3t d/dt - 2u d/du)
#   kdv_const (poly0)  expect Galilean + deformed scaling (t, t^2 terms)
#   kdv_cubic (poly)   control: expect nothing (no polynomial g keeps the scaling)
# Each job: the loop chain, then the oracle (true generators given; reuses the chain's baselines). 3 jobs in parallel.
# Trainings with the symmetry loss need 5th-order jets (about 6x slower than for Burgers): expect several hours.
# Run from anywhere on branch loop, venv active:   nohup bash runs/kdv_pilot.sh > logs/kdv_pilot.out 2>&1 &
cd "$(dirname "$0")/.."
mkdir -p logs/kdv_pilot
python3 -c "from symloop.data import save_all; save_all(names=('kdv_g0', 'kdv_const', 'kdv_cubic'))" || exit 1
export OMP_NUM_THREADS=2
echo "start $(date)"
for spec in kdv_g0:poly kdv_const:poly0 kdv_cubic:poly; do
  src=${spec%%:*}; arm=${spec##*:}
  ( start=$(date +%s)
    python3 -m symloop.loop configs/${src}_${arm}.json --experiment kdv_pilot && \
    python3 -c "import json; from compare.oracle import oracle; from symloop.train import Config; \
print(json.dumps(oracle(Config(equation='kdv', source='$src', arm='$arm'), 'kdv_pilot'), indent=1))"
    echo "elapsed $(( $(date +%s) - start )) s" ) > logs/kdv_pilot/${src}.log 2>&1 &
done
wait
echo "kdv_pilot done $(date)"
