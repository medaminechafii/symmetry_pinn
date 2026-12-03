#!/bin/bash
# First test of the comparison methods (compare/), on the ubuntu. Cubic data, N 1000, noise 1 %, k 0, seed 0.
#   UPINN with 4000 / 20000 / 50000 Adam steps (+ L-BFGS 2000): does it converge with more training?
#   PINN-SR at the authors' Burgers setting: how long does one run take?
#   LieNLSD full run (200 epochs; all singular values S are saved, so other thresholds can be checked offline)
# 5 jobs in parallel, one thread each. Results: results/compare_test/, logs: logs/compare_test/ (each ends with its time).
# Run from anywhere on branch loop, venv active:   nohup bash runs/compare_test.sh > logs/compare_test.out 2>&1 &
cd "$(dirname "$0")/.."
mkdir -p logs/compare_test
export OMP_NUM_THREADS=1
timed() {      # timed <log name> <command...>: runs the command, appends its wall time to the log
  local log="logs/compare_test/$1.log"; shift
  local start=$(date +%s)
  "$@" > "$log" 2>&1
  echo "elapsed $(( $(date +%s) - start )) s" >> "$log"
}
echo "start $(date)"
for steps in 4000 20000 50000; do
  timed upinn_adam$steps python3 -c "import json; from compare.upinn import UConfig, run; \
print(json.dumps(run(UConfig(adam_steps=$steps), 'compare_test'), indent=1))" &
done
timed pinn_sr python3 -m compare.pinn_sr --source cubic --experiment compare_test &
timed lienlsd python3 -m compare.lienlsd --source cubic --experiment compare_test &
wait
echo "compare_test done $(date)"
