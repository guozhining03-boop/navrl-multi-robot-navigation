#!/usr/bin/env bash
# Install this project's dependencies into the currently active Python environment.
# Prerequisite: activate your Python 3.10 environment first (see README section 8.3).
#
# Usage:
#   conda activate NavRL
#   bash scripts/install_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# 1. Normal, pip-resolvable dependencies (numpy, matplotlib, torch, etc.).
pip install -r requirements.txt

# 2. RL stack, installed without dependency resolution. The PyPI metadata for
#    tensordict/torchrl expects a newer torch, but the bundled upstream demo
#    runs correctly on torch 2.0.1 (the upstream source-build combination).
pip install --no-deps -r requirements-rl.txt

echo "Dependencies installed. Run: python evaluate.py --episodes 10 --steps 350"
