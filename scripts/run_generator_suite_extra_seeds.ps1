# Run the four generator-suite configs on additional seeds (Windows, native).
# Mirrors diverse_cod/run_generator_suite.sh but:
#   - uses extra seeds (default 5..9) so it does not overlap the committed seeds 0..4
#   - writes results to runs/generator_suite/<generator> (gitignored)
#   - does NOT pass --artifacts-dir, so the five local teachers are trained once and
#     shared by all four generators (artifacts/paper_reproduction/teachers_released_5k)
param(
    [int[]]$Seeds = @(5, 6, 7, 8, 9),
    [string[]]$Configs = @(
        "diverse_cod/config/generator_suite_qwen3.json",
        "diverse_cod/config/generator_suite_qwen15.json",
        "diverse_cod/config/generator_suite_smollm.json",
        "diverse_cod/config/generator_suite_phi35.json"
    )
)

# "Continue", not "Stop": in Windows PowerShell 5.1 redirected native stderr
# (e.g. Hugging Face warnings) would otherwise abort the script.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$python = ".\.venv-diverse-cod\Scripts\python.exe"
New-Item -ItemType Directory -Force logs | Out-Null
$seedArgs = $Seeds | ForEach-Object { "$_" }

foreach ($config in $Configs) {
    $generator = & $python -c "from pathlib import Path; import sys; from diverse_cod.run_experiments import load_config; print(Path(load_config(sys.argv[1])['results_dir']).name)" $config
    $log = "logs/generator_suite_${generator}_seeds$($Seeds -join '-').log"
    Write-Output "SUITE_START $config $(Get-Date -Format o)"
    & $python -m diverse_cod.run_experiments --config $config --stage all `
        --seeds @seedArgs --conditions kd cod random_8 diverse_8 `
        --results-dir "runs/generator_suite/$generator" *> $log
    Write-Output "SUITE_DONE $config exit=$LASTEXITCODE $(Get-Date -Format o)"
}
Write-Output "GENERATOR_SUITE_COMPLETE $(Get-Date -Format o)"
