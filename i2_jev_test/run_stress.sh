#!/bin/bash
# Stress test driver: waits for the running qwen17 arm, then scores KT (primary) and K variants on CPU, one arm at a time.
PY="${PYTHON:-python3}"; export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
cd "$(dirname "$0")"; mkdir -p out
while pgrep -f "run_checkers.py qwen17" >/dev/null; do sleep 30; done
for v in KT K; do
  for a in cos xenc laya nli; do
    NOISE=$v "$PY" run_checkers.py "$a" > "out/${a}_$v.log" 2>&1 && echo "ok ${a}_$v $(date -u +%H:%M)" >> out/progress.log || echo "FAIL ${a}_$v" >> out/progress.log
  done
done
touch out/stress.done
