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
  "$PY" box_robust.py "$stage" > "${stage}.log" 2>&1
  echo "ok ${stage}" | tee -a progress.log
}
run_stage prepare
run_stage retrieval
run_stage embeddings
run_stage phi
run_stage qwen_kr
run_stage nli
run_stage validate
outputs=(
  progress.log prepare.log retrieval.log embeddings.log phi.log qwen_kr.log nli.log validate.log
  noise_kr.npz misspellings_wikipedia.raw misspellings.json misspellings_provenance.json
  grounded_retrieval.json.gz scores_grounded_overlap.npz
  scores_embed.npz scores_phi.npz scores_qwen_kr.npz scores_nli_new.npz
  timing_embeddings.json timing_phi.json timing_qwen_kr.json timing_nli.json validation.json
)
tar -czf out.tgz "${outputs[@]}"
md5sum out.tgz > out.md5
touch all.done
