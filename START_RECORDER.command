#!/bin/bash
set -eu
cd -- "$(dirname -- "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "Recorder setup is missing. Run SETUP_RECORDER.command first."
  read -r -p "Press Return to close. " unused_reply
  exit 1
fi
exec .venv/bin/python recorder.py "$@"
