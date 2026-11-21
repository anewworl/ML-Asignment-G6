#!/usr/bin/env bash
# Rolling-origin evaluation: 3 extra test weeks per dataset (folds _w1.._w3, see t6.data.load),
# one seed each, for every main model. Then: python scripts/run_rolling_analysis.py
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
FOLDS="electricity_w1 electricity_w2 electricity_w3 traffic_w1 traffic_w2 traffic_w3"
$PY scripts/run_baselines.py --config configs/rolling_baselines.yaml
$PY scripts/run_deepar.py --config configs/rolling_deepar.yaml
$PY scripts/run_extra_models.py --models patchtst chronos2 --seeds 0 --datasets $FOLDS
