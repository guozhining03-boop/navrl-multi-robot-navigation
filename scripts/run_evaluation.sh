#!/usr/bin/env bash
# Run the full multi-robot evaluation and regenerate results/.
# Any extra arguments are forwarded to evaluate.py, e.g.:
#   scripts/run_evaluation.sh --episodes 10 --steps 350
set -euo pipefail
cd "$(dirname "$0")/.."
python evaluate.py "$@"
