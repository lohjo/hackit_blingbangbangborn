#!/usr/bin/env bash
# The whole check. Runs on Linux CI and on Windows under Git Bash.
set -euo pipefail

cd "$(dirname "$0")/.."

PY="${PYTHON:-python}"
if [ -x .venv/Scripts/python.exe ]; then
  PY=.venv/Scripts/python.exe
elif [ -x .venv/bin/python ]; then
  PY=.venv/bin/python
fi

echo "== python =="
"$PY" --version

echo "== every module compiles =="
"$PY" -m compileall -q app tests

echo "== tests =="
"$PY" -m pytest tests -q

echo
echo "check: ok"
