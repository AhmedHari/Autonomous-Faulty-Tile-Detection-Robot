#!/bin/zsh
set -e
classifier_dir="${0:A:h}"
project_dir="${classifier_dir:h:h:h}"
classifier_python="$project_dir/Analysis/Hammer Recorder/.venv/bin/python"
cd "$classifier_dir"
exec "$classifier_python" "$classifier_dir/demo.py"
