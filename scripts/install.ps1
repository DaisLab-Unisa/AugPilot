# Full AugPilot installation with one command, from the project folder:
#   powershell -ExecutionPolicy Bypass -File scripts\install.ps1
# Steps: (1) the interface environment (.venv), (2) the code of the third-party algorithms (Algorithms/), (3) the algorithm
# environments (envs/; some lock files install code from Algorithms/), (4) a report of which of the 210 algorithms can run on this machine.
# Each step can be rerun: it skips what is already there.
#   -SkipEnvs          do not create the algorithm environments (interface and recommender only)
#   -SkipAlgorithms    do not download the algorithm code
#   -Envs a,b          only these environments (default: tabular,argn,ts,ts_tf,graph); add gen_extra for the four synthcity generators
# The algorithms that need a manual step are listed at the end and in INSTALL.md.
param(
    [switch]$SkipEnvs,
    [switch]$SkipAlgorithms,
    [string[]]$Envs = @('tabular', 'argn', 'ts', 'ts_tf', 'graph')
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Step($n, $t) { Write-Host "`n=== $n. $t ===" -ForegroundColor Cyan }

Step 0 'Checks'
$py = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $py) { Write-Host 'Python 3.10 or later was not found in PATH: install it from https://www.python.org and rerun.' -ForegroundColor Red; exit 2 }
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Write-Host 'git was not found in PATH: install it from https://git-scm.com and rerun.' -ForegroundColor Red; exit 2 }
Write-Host "python: $(& python --version)  git: $(& git --version)"

Step 1 'Interface, recommender and knowledge base (.venv)'
if (-not (Test-Path '.venv\Scripts\python.exe')) { & python -m venv .venv }
& .venv\Scripts\python -m pip install --quiet --upgrade pip
& .venv\Scripts\python -m pip install --quiet -r envs_lock\interface.txt
if ($LASTEXITCODE -ne 0) { Write-Host 'Installing the interface packages failed.' -ForegroundColor Red; exit 1 }
Write-Host 'ok'

if (-not $SkipAlgorithms) {
    Step 2 'Third-party algorithm code (git clone at the version used in the benchmark, with our patches where they are distributed)'
    & .venv\Scripts\python scripts\fetch_algorithms.py
    if ($LASTEXITCODE -ne 0) { Write-Host 'Some downloads failed: rerun the command, folders already downloaded are skipped.' -ForegroundColor Yellow }
}

if (-not $SkipEnvs) {
    Step 3 "Algorithm environments: $($Envs -join ', ') (several GB: PyTorch, TensorFlow, PyG)"
    & powershell -NoProfile -ExecutionPolicy Bypass -File scripts\setup_envs.ps1 -Envs ($Envs -join ',')
    if ($LASTEXITCODE -ne 0) { Write-Host 'Some environments were not created: see envs_setup.log. Continuing.' -ForegroundColor Yellow }
}

Step 4 'Check: which algorithms can run on this machine'
& .venv\Scripts\python scripts\verify_install.py
Write-Host "`nStart the interface:    .venv\Scripts\python -m web_ui.app   (http://127.0.0.1:5005)"
Write-Host 'Without the assistant:  $env:ASSISTANT_ENABLED = "0"   before starting. With the assistant: see INSTALL.md.'
exit 0
