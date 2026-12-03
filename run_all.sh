#!/bin/zsh
# Run every scenario + lesion experiments (each ~0.5-1 min on an M4 Max), 4 at a time:
# each run renders video on the GPU, and more than about 4 renderers at once run it out of memory.
cd "$(dirname "$0")"
mkdir -p logs
PY=.venv/bin/python
print -l \
  "loom --duration 1.5" \
  "loom --duration 1.5 --silence DNp01" \
  "loom --duration 1.5 --silence LPLC2" \
  "loom_front --duration 1.5" \
  "bitter" "sugar" "sugar_meal" "food_choice" "heat" "wind" |
  xargs -P 4 -I{} sh -c '$0 fly_world.py $1 > "logs/$(echo "$1" | tr " " "_").log" 2>&1' $PY {}
grep -h -E "TAKEOFF|Done" logs/*.log
