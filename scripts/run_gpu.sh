#!/usr/bin/env bash
# Every GPU step of the evaluation, in order, for one unattended Kaggle run.
# A failed step is logged and the run moves on, so one problem does not cost
# the results of the others. Outputs go to results/; timings to results/run_log.txt.
#
#   bash scripts/run_gpu.sh            # from the repository root, HF_TOKEN set
#
# Resuming, so a session that stops loses little:
#   - with HF_WRITE_TOKEN set, results/ is fetched from a private Hugging Face
#     dataset first and uploaded after every step (and every 25 cards and every
#     5 answered questions inside the long steps); see pramaan/checkpoint.py
#   - an earlier Kaggle version's output attached as an input is used too
# Cards and answers then skip what is already there, and a step whose output
# file already exists is not run again.
set -u
mkdir -p results
python scripts/checkpoint.py pull

log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a results/run_log.txt; }

step() {
  local name="$1"; shift
  log "start $name"
  if "$@"; then log "done  $name"; else log "FAILED $name (exit $?)"; fi
  python scripts/checkpoint.py push -m "after $name" > /dev/null
}

# Runs the step only if its output file is missing or empty.
step_once() {
  local out="$1"; shift
  if [ -s "$out" ]; then log "skip  $1 ($out already there)"; else step "$@"; fi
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
step_once results/check_dense_dev.json \
  dense-check    python scripts/eval_retrieval.py --split dev --dense param2 --out results/check_dense_dev.json
step cards       python scripts/build_cards.py
# A6 on dev first: it chooses how Patram's scores re-order the search results,
# which the answers step (setting rerank1/image+card) and the test run then use.
step_once results/a6_rerank_dev.json \
  rerank-dev     python scripts/eval_rerank.py --split dev
step answers     python scripts/eval_answers.py --n 150
step_once results/a1_retrieval.json \
  retrieval      python scripts/eval_retrieval.py --dense param2 --out results/a1_retrieval.json
step_once results/a4_language.json \
  lang-deps      bash -c "pip install -q IndicTransToolkit && pip install -q transformers==4.57.6"
step_once results/a4_language.json \
  language       python scripts/eval_language.py
# A5: dev papers first, to see the prompts behave before the test claims.
# Always run: the script skips replies already stored, so a later session adds
# only new settings (such as the two-step check) to the same claims.
step claims-dev  python scripts/eval_claims.py --split dev --pairs 15
step claims      python scripts/eval_claims.py --split test --pairs 70
step_once results/a6_rerank_test.json \
  rerank         python scripts/eval_rerank.py --split test
log "all steps attempted"
