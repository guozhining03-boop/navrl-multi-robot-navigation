#!/usr/bin/env bash
# Run the metric self-check over results/metrics.json.
set -euo pipefail
cd "$(dirname "$0")/.."
python tests/check_metrics.py
