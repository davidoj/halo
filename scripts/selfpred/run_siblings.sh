#!/usr/bin/env bash
# Run the whole matched-siblings experiment (PREREG_SIBLINGS.md) in order, stopping at the gate if it fails.
# Everything is logged to siblings-run.log; attach that file to share the results.
set -euo pipefail
cd "$(dirname "$0")"
LOG=siblings-run.log
step() { echo; echo "===== $(date '+%H:%M:%S') $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; }

step modal run siblings.py::step1_data
step modal run siblings.py::step2_siblings
step modal run siblings.py::step3_gate
step modal run modal_judge.py::judge_until_done
step modal run siblings.py::step5_analyze

if ! tail -n 40 "$LOG" | grep -q -- "-> PASS"; then
  echo | tee -a "$LOG"
  echo "Gate did not pass (or did not run): stopping before the predictor step. See $LOG." | tee -a "$LOG"
  exit 0
fi

step modal run siblings.py::step4_predict
step modal run siblings.py::step5_analyze
echo "Done. Results are at the end of $LOG." | tee -a "$LOG"
