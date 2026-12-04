#!/usr/bin/env bash
# Windows Git Bash: bash run_app.sh
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PY=".venv-demo/Scripts/python.exe"
if [[ ! -f "$PY" ]]; then
    printf '%s\n' "Missing .venv-demo. Create it with: py -3.13 -m venv .venv-demo" "Then run: .venv-demo/Scripts/python.exe -m pip install -r requirements-demo.txt" >&2
    exit 1
fi
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 13) else 1)'; then
    printf '%s\n' "Expected Python 3.13 in .venv-demo. See README." >&2
    exit 1
fi
if ! "$PY" -c 'import streamlit'; then
    printf '%s\n' "Install dependencies: .venv-demo/Scripts/python.exe -m pip install -r requirements-demo.txt" >&2
    exit 1
fi
exec "$PY" -m streamlit run app.py --server.address 127.0.0.1
