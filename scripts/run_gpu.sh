#!/usr/bin/env bash
# Every GPU step of the evaluation, in order, for one unattended Kaggle run.
# A failed step is logged and the run moves on, so one problem does not cost
# the results of the others. Outputs go to results/; timings to results/run_log.txt.
#
#   bash scripts/run_gpu.sh            # from the repository root, HF_TOKEN set
#
# Resuming: if an earlier run's output is attached as a Kaggle input, its
# cards.jsonl and answers.jsonl are copied in first, and the card and answer
# steps skip whatever is already there.
set -u
mkdir -p results
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a results/run_log.txt; }

step() {
  local name="$1"; shift
  log "start $name"
  if "$@"; then log "done  $name"; else log "FAILED $name (exit $?)"; fi
}

for name in cards.jsonl answers.jsonl; do
  earlier=$(find /kaggle/input -path "*results/$name" 2>/dev/null | head -n 1)
  if [ -n "$earlier" ] && [ ! -s "results/$name" ]; then
    cp "$earlier" "results/$name"
    log "resumed $name from $earlier ($(wc -l < "results/$name") lines)"
  fi
done

step prepare     python scripts/prepare_spiqa.py
# Early check of the dense encoder, which has not run on a GPU before: a
# failure here shows in the log hours before the real retrieval step.
step dense-check python scripts/eval_retrieval.py --split dev --dense param2 --out results/check_dense_dev.json
step cards       python scripts/build_cards.py
step answers     python scripts/eval_answers.py --n 150
step retrieval   python scripts/eval_retrieval.py --dense param2 --out results/a1_retrieval.json
step lang-deps   bash -c "pip install -q IndicTransToolkit && pip install -q transformers==4.57.6"
step language    python scripts/eval_language.py
log "all steps attempted"
