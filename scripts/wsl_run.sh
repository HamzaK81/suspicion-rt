#!/usr/bin/env bash
# Run a command inside the project's virtual environment from anywhere in WSL:
#   bash scripts/wsl_run.sh python -m srt.run --config configs/demo.yaml
set -e
VENV="${VENV:-$HOME/.venvs/suspicion-rt}"
cd "$(dirname "$0")/.."
source "$VENV/bin/activate"
exec "$@"
