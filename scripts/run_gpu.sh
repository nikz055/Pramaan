#!/usr/bin/env bash
# Every GPU step of the evaluation, in order, for one unattended Kaggle run.
# A failed step is logged and the run moves on, so one problem does not cost
# the results of the others. Outputs go to results/; timings to results/run_log.txt.
#
#   bash scripts/run_gpu.sh            # from the repository root, HF_TOKEN set
set -u
mkdir -p results
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a results/run_log.txt; }

step() {
  local name="$1"; shift
  log "start $name"
  if "$@"; then log "done  $name"; else log "FAILED $name (exit $?)"; fi
}

step prepare     python scripts/prepare_spiqa.py
step cards       python scripts/build_cards.py
step answers     python scripts/eval_answers.py --n 150
step retrieval   python scripts/eval_retrieval.py --dense param2 --out results/a1_retrieval.json
step lang-deps   bash -c "pip install -q IndicTransToolkit && pip install -q transformers==4.57.6"
step language    python scripts/eval_language.py
log "all steps attempted"
