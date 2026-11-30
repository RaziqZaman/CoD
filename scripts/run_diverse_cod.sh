#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
.venv-diverse-cod/bin/python -m diverse_cod.run_experiments \
  --config diverse_cod/config/primary.json --stage all \
  --results-dir runs/primary --artifacts-dir runs/artifacts/primary "$@"
