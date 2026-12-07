#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export VLLM_USE_FLASHINFER_SAMPLER=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
PY="${PYTHON:-python3}"  # needs a GPU with vLLM installed
: > progress.log
run_stage() {
  local stage=$1
  "$PY" box_answer_judge.py "$stage" > "${stage}.log" 2>&1
  echo "ok ${stage}" | tee -a progress.log
}
run_stage qwen
run_stage phi
run_stage validate
outputs=(
  progress.log qwen.log phi.log validate.log
  generated_answers.json scores_answer_judge.npz scores_para_qwen.npz scores_para_phi.npz
  timing_qwen.json timing_phi.json validation.json
)
tar -czf out.tgz "${outputs[@]}"
md5sum out.tgz > out.md5
touch all.done
