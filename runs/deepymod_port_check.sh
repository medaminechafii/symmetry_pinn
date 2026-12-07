#!/bin/bash
# DeePyMoD port check on THEIR Burgers example (runs/deepymod_their_data.py; their data recipe, seeds and settings):
#   1.   5 % noise, threshold 0.1, their train() loop     pass: terms {u_xx, u u_x}, near their 0.0951 / -1.0045
#   2.   5 % noise, threshold 0.1, our loop (65e213a)     pass: same
#   3. 100 % noise, threshold 0.3, their train() loop     pass: terms {u_xx, u u_x}, near their 0.0676 / -1.0867
#   4. 100 % noise, threshold 0.3, our loop               pass: same
# Needs the their_logic switch in compare/deepymod.py. 4 jobs in parallel, one thread each; each log ends with its
# wall time. Results: results/deepymod_their_data/*.json
# Run from anywhere on branch loop, venv active:   nohup bash runs/deepymod_port_check.sh > logs/deepymod_port_check.out 2>&1 &
cd "$(dirname "$0")/.."
mkdir -p logs/deepymod_port
python3 -c "import compare.deepymod as M; assert hasattr(M.DConfig(), 'their_logic'), 'their_logic switch missing'" || exit 1
export OMP_NUM_THREADS=1
timed() {      # timed <log name> <command...>: runs the command, appends its wall time to the log
  local log="logs/deepymod_port/$1.log"; shift
  local start=$(date +%s)
  "$@" > "$log" 2>&1
  echo "elapsed $(( $(date +%s) - start )) s" >> "$log"
}
echo "start $(date)"
timed n5_theirs   python3 runs/deepymod_their_data.py --noise 0.05 --logic theirs &
timed n5_ours     python3 runs/deepymod_their_data.py --noise 0.05 --logic ours &
timed n100_theirs python3 runs/deepymod_their_data.py --noise 1.0 --logic theirs &
timed n100_ours   python3 runs/deepymod_their_data.py --noise 1.0 --logic ours &
wait
echo "done $(date)"
for f in results/deepymod_their_data/*.json; do
  python3 -c "import json; d = json.load(open('$f')); print('$f', {k: round(v, 4) for k, v in d['terms'].items()}, 'correct', d['correct_terms'], 'mean rel err %.4f' % d['mean_rel_err'], 'iters', d['final']['iterations'])"
done
