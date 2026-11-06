#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv-diverse-cod
.venv-diverse-cod/bin/python -m pip install --upgrade pip
.venv-diverse-cod/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.venv-diverse-cod/bin/python -m pip install -r requirements-diverse-cod.txt
.venv-diverse-cod/bin/python -m pip freeze > requirements-diverse-cod.lock.txt
.venv-diverse-cod/bin/python -m diverse_cod.smoke_cuda
