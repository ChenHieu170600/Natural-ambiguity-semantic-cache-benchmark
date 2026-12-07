#!/bin/bash
# Scores any checker arm without an output file. Requires the packages in requirements.txt.
PY="${PYTHON:-python3}"; export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
cd "$(dirname "$0")"; mkdir -p out
for a in cos cosbge xenc nli laya; do
  [ -s "out/$a.json" ] && continue
  "$PY" run_cliffs.py "$a" > "out/$a.log" 2>&1 && echo "ok $a $(date -u +%H:%M)" >> out/progress.log || echo "FAIL $a" >> out/progress.log
done
touch out/all.done
