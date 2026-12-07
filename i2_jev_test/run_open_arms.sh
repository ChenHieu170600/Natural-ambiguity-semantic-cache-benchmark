#!/bin/bash
# Run the three open checker arms one after another on CPU (avoids core contention).
PY="${PYTHON:-python3}"; export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
cd "$(dirname "$0")"; mkdir -p out
for a in ${ARMS:-laya qwen06 qwen17}; do
  "$PY" run_checkers.py "$a" > "out/$a.log" 2>&1 && echo "ok $a $(date -u +%H:%M)" >> out/progress.log || echo "FAIL $a" >> out/progress.log
done
touch out/open_arms.done
