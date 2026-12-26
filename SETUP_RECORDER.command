#!/bin/bash
set -eu
cd -- "$(dirname -- "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
fi
.venv/bin/python -m pip install --disable-pip-version-check --no-cache-dir -r requirements.txt
.venv/bin/python -m pip freeze > requirements-lock.txt
echo "Setup complete. Double-click START_RECORDER.command."
read -r -p "Press Return to close. " unused_reply
