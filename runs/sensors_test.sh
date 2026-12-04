#!/bin/bash
# Sensor layout (PINN-SR's regime): cubic, 10 sensors x 100 times (N 1000), noise 1 %, k 0, seed 0 -> results/sensors/
#   1. our loop (default rule), then the oracle (true scaling given; reuses the loop's baselines)
#   2. PINN-SR as published (their ADO Adam: lr 1e-3, betas 0.99 / 0.9)
#   3. PINN-SR, known backbone (our adjusted ADO Adam: lr 1e-4, betas 0.9 / 0.999)
#   4. DeePyMoD, whole right-hand side unknown
#   5. DeePyMoD, known operator
# 5 jobs in parallel, one thread each; each log ends with its wall time. UPINN is left out (too slow to converge).
# Run from anywhere on branch loop, venv active:   nohup bash runs/sensors_test.sh > logs/sensors_test.out 2>&1 &
cd "$(dirname "$0")/.."
mkdir -p logs/sensors
# the sensor data file (written only if missing; the scattered files are not touched)
python3 -c "
import numpy as np
from symloop import data as D
p = D.sparse_path('cubic', 1000, 1, 'sensors')
if not p.exists():
    t, U = D.make_dense('cubic')
    np.savez(p, **D.make_sparse(t, U, 1000, 1, 'sensors'), nu=D.NU)
    print('wrote', p)
" || exit 1
export OMP_NUM_THREADS=1
timed() {      # timed <log name> <command...>: runs the command, appends its wall time to the log
  local log="logs/sensors/$1.log"; shift
  local start=$(date +%s)
  "$@" > "$log" 2>&1
  echo "elapsed $(( $(date +%s) - start )) s" >> "$log"
}
echo "start $(date)"
timed loop_oracle bash -c "python3 -m symloop.loop configs/sensors_cubic.json --experiment sensors && \
  python3 -c \"import json; from compare.oracle import oracle; from symloop.train import Config; \
print(json.dumps(oracle(Config(source='cubic', layout='sensors'), 'sensors'), indent=1))\"" &
timed pinn_sr_published python3 -c "import json; from compare.pinn_sr import SRConfig, run; \
print(json.dumps(run(SRConfig(source='cubic', layout='sensors', ado_lr=1e-3, ado_betas=(0.99, 0.9)), 'sensors'), indent=1))" &
timed pinn_sr_kb python3 -c "import json; from compare.pinn_sr import SRConfig, run; \
print(json.dumps(run(SRConfig(source='cubic', layout='sensors', known_backbone=True), 'sensors'), indent=1))" &
timed deepymod python3 -c "import json; from compare.deepymod import DConfig, run; \
print(json.dumps(run(DConfig(source='cubic', layout='sensors'), 'sensors'), indent=1))" &
timed deepymod_ko python3 -c "import json; from compare.deepymod import DConfig, run; \
print(json.dumps(run(DConfig(source='cubic', layout='sensors', known_op=True), 'sensors'), indent=1))" &
wait
echo "sensors_test done $(date)"
