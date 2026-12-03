#!/bin/zsh
# Run every scenario + lesion experiments in parallel (each ~0.5-1 min on an M4 Max).
cd "$(dirname "$0")"
mkdir -p logs
PY=.venv/bin/python
$PY fly_world.py loom       --duration 1.5                 > logs/loom.log 2>&1 &
$PY fly_world.py loom       --duration 1.5 --silence DNp01 > logs/loom_noGF.log 2>&1 &
$PY fly_world.py loom       --duration 1.5 --silence LPLC2 > logs/loom_noLPLC2.log 2>&1 &
$PY fly_world.py loom_front --duration 1.5                 > logs/loom_front.log 2>&1 &
$PY fly_world.py bitter                                    > logs/bitter.log 2>&1 &
$PY fly_world.py sugar                                     > logs/sugar.log 2>&1 &
$PY fly_world.py food_choice                               > logs/food_choice.log 2>&1 &
$PY fly_world.py heat                                      > logs/heat.log 2>&1 &
$PY fly_world.py wind                                      > logs/wind.log 2>&1 &
wait
grep -h -E "TAKEOFF|Done" logs/*.log
