#!/usr/bin/env bash
set -euo pipefail

configs=(
  diverse_cod/config/generator_suite_qwen15.json
  diverse_cod/config/generator_suite_smollm.json
  diverse_cod/config/generator_suite_qwen3.json
  diverse_cod/config/generator_suite_phi35.json
)

for config in "${configs[@]}"; do
  echo "SUITE_START ${config} $(date --iso-8601=seconds)"
  .venv-diverse-cod/bin/python -m diverse_cod.run_experiments \
    --config "${config}" --stage all \
    --conditions kd cod random_8 diverse_8
  echo "SUITE_DONE ${config} $(date --iso-8601=seconds)"
done

echo "GENERATOR_SUITE_COMPLETE $(date --iso-8601=seconds)"
