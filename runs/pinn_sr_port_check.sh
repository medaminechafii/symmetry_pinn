#!/bin/bash
# PINN-SR port check on THEIR Burgers data (runs/pinn_sr_their_data.py; their sensors, seed, 10 % noise):
#   1. published ADO Adam (lr 1e-3, betas 0.99 / 0.9)      pass: terms {u u_x, u_xx}, coefficients near -1.009 / 0.099
#   2. adjusted ADO Adam (lr 1e-4, betas 0.9 / 0.999)       pass: same
#   3. adjusted + known backbone (mode of our comparison)    pass: only u_xx kept, ~0.1 (their g = 0)
# 3 jobs in parallel, one thread each; each log ends with its wall time. Results: results/pinn_sr_their_data/*.json
# Run from anywhere on branch loop, venv active:   nohup bash runs/pinn_sr_port_check.sh > logs/pinn_sr_port_check.out 2>&1 &
cd "$(dirname "$0")/.."
mkdir -p logs/pinn_sr_port
export OMP_NUM_THREADS=1
timed() {      # timed <log name> <command...>: runs the command, appends its wall time to the log
  local log="logs/pinn_sr_port/$1.log"; shift
  local start=$(date +%s)
  "$@" > "$log" 2>&1
  echo "elapsed $(( $(date +%s) - start )) s" >> "$log"
}
echo "start $(date)"
python3 runs/pinn_sr_their_data.py --help > /dev/null || exit 1
[ -f data/external/burgers.mat ] || python3 -c "
import subprocess, sys; sys.path.insert(0, 'runs'); import pinn_sr_their_data as R
from pathlib import Path; p = Path('data/external/burgers.mat'); p.parent.mkdir(parents=True, exist_ok=True)
subprocess.run(['curl', '-sL', '-o', str(p), R.URL], check=True)" || exit 1
timed published python3 runs/pinn_sr_their_data.py --adam published &
timed adjusted  python3 runs/pinn_sr_their_data.py --adam adjusted &
timed known_bb  python3 runs/pinn_sr_their_data.py --adam adjusted --known-backbone &
wait
echo "done $(date)"
for f in results/pinn_sr_their_data/*.json; do
  python3 -c "import json; d = json.load(open('$f')); print('$f', d['terms'], 'correct', d['correct_terms'], 'mean rel err %.4f' % d['mean_rel_err'])"
done
