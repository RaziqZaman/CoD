#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:---gpu}"
case "$mode" in
  --gpu) environment=.venv-diverse-cod ;;
  --analysis) environment=.venv-analysis ;;
  --cpu-tests) environment=.venv-tests ;;
  *) echo "Usage: $0 [--gpu|--analysis|--cpu-tests]" >&2; exit 2 ;;
esac
"${PYTHON:-python3}" -m venv "$environment"
python="$environment/bin/python"
if [[ "$mode" == --analysis ]]; then
  "$python" -m pip install -r requirements-analysis.txt
elif [[ "$mode" == --cpu-tests ]]; then
  "$python" -m pip install torch==2.8.0+cpu -c requirements-cpu-constraints.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu
  "$python" -m pip install -r requirements-tests.txt
else
  "$python" -m pip install -r requirements-diverse-cod.lock.txt \
    --extra-index-url https://download.pytorch.org/whl/cu128
  "$python" -m diverse_cod.smoke_cuda
fi
"$python" -m pip check
echo "Environment ready: $environment (the recorded lockfile was not modified)."
