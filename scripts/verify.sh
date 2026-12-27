#!/usr/bin/env bash
# Checks to run before calling a change done (see AGENTS.md). No GPU needed.
#   bash scripts/verify.sh
set -u
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
fail=0
check() {
  local name="$1"; shift
  if "$@" > /tmp/pramaan_verify.log 2>&1; then
    echo "ok    $name"
  else
    echo "FAIL  $name"; tail -n 20 /tmp/pramaan_verify.log; fail=1
  fi
}

check "byte-compile pramaan/ scripts/ app.py eval.py" "$PY" -m compileall -q pramaan scripts app.py eval.py
check "shell syntax" bash -n scripts/run_gpu.sh scripts/verify.sh
if "$PY" -m ruff --version > /dev/null 2>&1; then
  check "ruff lint" "$PY" -m ruff check .
else
  echo "skip  ruff (pip install ruff)"
fi
check "unit tests" "$PY" -m pytest -q
if [ -f data/processed/elements.jsonl ]; then
  check "eval.py reprints every table" "$PY" eval.py
else
  echo "skip  eval.py (run python scripts/prepare_spiqa.py first)"
fi
[ "$fail" = 0 ] && echo "all checks passed" || { echo "some checks failed"; exit 1; }
