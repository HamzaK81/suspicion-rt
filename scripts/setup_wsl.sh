#!/usr/bin/env bash
# One-time setup inside Ubuntu (WSL2). Creates a virtual environment in your
# Linux home folder (venvs on /mnt/c are slow) and installs the dependencies.
set -euo pipefail

VENV="${VENV:-$HOME/.venvs/suspicion-rt}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"

python3 -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip
"$VENV/bin/pip" install -r "$REPO/requirements.txt"

"$VENV/bin/python" - <<'PY'
import torch
ok = torch.cuda.is_available()
print("torch", torch.__version__, "| CUDA available:", ok,
      "|", torch.cuda.get_device_name(0) if ok else "running on CPU")
PY

echo
echo "Done. Activate with:  source $VENV/bin/activate"
