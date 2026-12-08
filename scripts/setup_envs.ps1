# Recreates the AugPilot environments (envs/<name>) from the lock files in envs_lock/.
# It uses uv: it installs Python 3.10 if missing and installs the exact locked versions with --no-deps
# (each lock file is a complete pip freeze, so every dependency is already listed).
#
# Usage, from the project folder:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_envs.ps1                  # all five
#   powershell -ExecutionPolicy Bypass -File scripts\setup_envs.ps1 -Envs graph,ts   # some of them
#   add gen_extra to the list for the four synthcity generators (it has no lock file)
#   add interface to the list to install the packages of the interface environment (.venv) from envs_lock\interface.txt
# Safe to rerun: an environment that already imports its key packages is not reinstalled.
param(
    [string[]]$Envs = @('tabular', 'argn', 'ts', 'ts_tf', 'graph'),
    [string]$Python = '3.10',
    [string]$Root = ''      # folder where envs/ and .venv are created (default: this repository); the lock files always come from this repository
)
$ErrorActionPreference = 'Continue'
$repo = Split-Path -Parent $PSScriptRoot
$root = if ($Root) { $Root } else { $repo }
Set-Location $root
$log = Join-Path $root 'envs_setup.log'
function Log($m) { $line = "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $m; Write-Output $line; Add-Content -Path $log -Value $line -Encoding utf8 }

# 1. uv
$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv) {
    $cand = Join-Path $env:USERPROFILE '.local\bin\uv.exe'
    if (-not (Test-Path $cand)) {
        Log 'uv not found: installing it with the official script from astral.sh'
        powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex" | Out-Null
    }
    $uv = $cand
}
if (-not (Test-Path $uv)) { Log 'ERROR: uv is not available'; exit 2 }
Log "uv: $(& $uv --version)"

# 2. Python 3.10 managed by uv
& $uv python install $Python 2>&1 | ForEach-Object { Log $_ }

# Key imports used to check each environment
$check = @{
    tabular = 'import torch, sklearn, imblearn, ctgan, xgboost, smote_variants, arfpy; print(torch.__version__, torch.cuda.is_available())'
    argn    = 'import torch, mostlyai.engine; print(torch.__version__, torch.cuda.is_available())'
    ts      = 'import torch, tsgm, tsaug; print(torch.__version__, torch.cuda.is_available())'
    ts_tf   = 'import tensorflow as tf; print(tf.__version__)'
    graph   = 'import torch, torch_geometric, torch_scatter; print(torch.__version__, torch.cuda.is_available())'
}

$failed = @()
# With -File, a list "a,b,c" arrives as a single string: split it on the commas.
$Envs = @($Envs | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })

# PyPI packages that the lock files do not contain (smote-variants, tsaug, ...):
# envs_lock\extras_<env>.txt is installed with its dependencies, envs_lock\extras_<env>_nodeps.txt with --no-deps
# (smote-variants would otherwise pull in heavy packages).
function Install-Extras($e, $py) {
    foreach ($suffix in @('', '_nodeps')) {
        $ex = Join-Path $repo "envs_lock\extras_$e$suffix.txt"
        if (-not (Test-Path $ex)) { continue }
        $a = @('pip', 'install', '--python', $py, '-r', $ex)
        if ($suffix) { $a += '--no-deps' }
        Log "${e}: installing additional packages ($((Get-Content $ex) -join ', '))"
        & $uv @a 2>&1 | ForEach-Object { Log $_ }
        if ($LASTEXITCODE -ne 0) { return $false }
    }
    return $true
}

# PyTorch build of each environment, chosen from the GPU, the NVIDIA driver and the CUDA of this machine (scripts\torch_plan.py).
$planPy = (Get-Command python -ErrorAction SilentlyContinue).Source
function Get-TorchPlan($e, $lock, $out) {
    if (-not $planPy) { return $null }
    $j = & $planPy (Join-Path $repo 'scripts\torch_plan.py') --env $e --lock $lock --out $out --json 2>$null
    if ($LASTEXITCODE -ne 0) { return $null }
    try { return (($j -join "`n") | ConvertFrom-Json) } catch { return $null }
}
# Reinstalls the torch packages of the lock file when the installed build does not match the plan (for example a CPU build on a machine with a GPU).
function Repair-Torch($e, $py, $lock, $plan) {
    & $planPy (Join-Path $repo 'scripts\torch_plan.py') --env $e --check --envs-dir (Join-Path $root 'envs') | ForEach-Object { Log $_ }
    if ($LASTEXITCODE -eq 0) { return $true }
    $p = $plan.plans.$e
    $pk = @(); foreach ($n in 'torch', 'torchvision', 'torchaudio') { if (Select-String -Path $lock -Pattern "^$n==" -Quiet) { $pk += "$n==" + $p.$n } }
    Log "${e}: the installed torch does not match the plan: installing $($pk -join ' ') from $($p.index_url)"
    & $uv pip install --python $py --no-deps --reinstall @pk --index-url $p.index_url --extra-index-url 'https://pypi.org/simple' --index-strategy unsafe-best-match 2>&1 | ForEach-Object { Log $_ }
    return ($LASTEXITCODE -eq 0)
}

foreach ($e in $Envs) {
    $py = Join-Path $root "envs\$e\Scripts\python.exe"
    if ($e -eq 'gen_extra') {
        # No lock file: environment of the four synthcity generators (gx-nflow, gx-adsgan, gx-bayesnet, gx-privbayes).
        if (-not (Test-Path $py)) { & $uv venv (Join-Path $root "envs\gen_extra") --python $Python --seed 2>&1 | ForEach-Object { Log $_ } }
        $ok = & $py -c "import synthcity.plugins" 2>$null
        if ($LASTEXITCODE -eq 0) { Log "gen_extra already ready: skipping"; continue }
        Log "gen_extra: installing synthcity==0.2.12 opacus==1.4.1 'pgmpy<1.0'"
        & $uv pip install --python $py 'synthcity==0.2.12' 'opacus==1.4.1' 'pgmpy<1.0' 2>&1 | ForEach-Object { Log $_ }
        if ($LASTEXITCODE -ne 0) { Log "ERROR: installing gen_extra failed"; $failed += $e } else { Log "gen_extra OK" }
        continue
    }
    if ($e -eq 'interface') {
        # Interface environment (.venv): web interface, and main.py / run_modality.py when they run without envs/<name>.
        $ipy = Join-Path $root '.venv\Scripts\python.exe'
        if (-not (Test-Path $ipy)) { & $uv venv (Join-Path $root '.venv') --python $Python --seed 2>&1 | ForEach-Object { Log $_ } }
        & $uv pip install --python $ipy -r (Join-Path $repo 'envs_lock\interface.txt') 2>&1 | ForEach-Object { Log $_ }
        if ($LASTEXITCODE -ne 0) { Log 'ERROR: installing interface failed'; $failed += $e } else { Log 'interface OK' }
        continue
    }
    $lock = Join-Path $repo "envs_lock\$e.txt"
    if (-not (Test-Path $lock)) { Log "ERROR: $lock is missing"; $failed += $e; continue }
    $base = $false
    if (Test-Path $py) {
        $ok = & $py -c $check[$e] 2>$null
        if ($LASTEXITCODE -eq 0) { Log "$e already ready ($ok): skipping the lock file"; $base = $true }
    }
    if (-not $base) {
        Log "${e}: creating the venv and installing $((Get-Content $lock).Count) packages"
        & $uv venv (Join-Path $root "envs\$e") --python $Python --seed 2>&1 | ForEach-Object { Log $_ }
        $useLock = $lock; $idx = 'https://download.pytorch.org/whl/cu124'; $fl = 'https://data.pyg.org/whl/torch-2.6.0+cu124.html'
        $plan = if ($e -ne 'ts_tf') { Get-TorchPlan $e $lock (Join-Path $root "envs_lock_$e.plan.txt") } else { $null }
        if ($plan) {
            $pp = $plan.plans.$e; $useLock = Join-Path $root "envs_lock_$e.plan.txt"; $idx = $pp.index_url
            if ($pp.find_links) { $fl = $pp.find_links }
            Log "${e}: PyTorch build chosen for this machine: $($pp.torch) ($($pp.note))"
        }
        $uvArgs = @('pip', 'install', '--python', $py, '--no-deps', '-r', $useLock,
                  '--index-strategy', 'unsafe-best-match',
                  '--extra-index-url', $idx,
                  '--find-links', $fl)
        & $uv @uvArgs 2>&1 | ForEach-Object { Log $_ }
        if ($LASTEXITCODE -ne 0) { Log "ERROR: installing $e failed"; $failed += $e; continue }
    }
    if ($e -ne 'ts_tf') {
        $plan = Get-TorchPlan $e $lock (Join-Path $env:TEMP "plan_$e.txt")
        if ($plan -and -not (Repair-Torch $e $py $lock $plan)) { Log "ERROR: torch of $e could not be set to the planned build"; $failed += $e; continue }
    }
    if (-not (Install-Extras $e $py)) { Log "ERROR: additional packages of $e were not installed"; $failed += $e; continue }
    $ok = & $py -c $check[$e] 2>&1
    if ($LASTEXITCODE -ne 0) { Log "ERROR: check of $e failed: $ok"; $failed += $e } else { Log "$e OK: $ok" }
}
if ($failed.Count -gt 0) { Log "DONE with errors: $($failed -join ', ')"; exit 1 }
Log 'DONE: all environments ready'
exit 0
