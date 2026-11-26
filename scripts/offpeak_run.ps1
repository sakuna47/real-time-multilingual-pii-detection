# Off-peak DeepSeek run: fills the dataset gaps found on 2026-11-26, then rebuilds checks and splits.
#
#   powershell -ExecutionPolicy Bypass -File scripts\offpeak_run.ps1            # real run
#   powershell -ExecutionPolicy Bypass -File scripts\offpeak_run.ps1 -DryRun    # offline, writes to a scratch data root
#
# Steps (each logged; the script stops at the first failure):
#   0. refuse to start in DeepSeek peak hours (Sri Lanka time, Mon-Fri 06:30-09:30 and 11:30-15:30) unless -Force
#   1. back up data/generated, data/validated, data/splits
#   2. read the live DeepSeek balance into configs/llm.toml; stop if below -MinBalance (top up first)
#   3. paid: Nemotron records with ID numbers (SSN -> NIC, tax id -> TIN) and IP addresses
#   4. paid: the remaining local WildChat prompts (real chat-prompt style)
#   5. paid: Tamil code-mixed hard negatives (ta-en, ta-rom)
#   6. free: re-fill all unreviewed records with held-out name pools (no test name in training)
#   7. free: checks -> splits -> validator -> leakage report -> cost report
# The pipeline's own budget guard stops between chunks if the estimated balance falls below $0.50.

param(
    [switch]$DryRun,
    [switch]$Force,
    [double]$MinBalance = 2.50,
    [int]$NemotronNew = 1800,
    [int]$WildchatNew = 870,
    [int]$TamilNegPerVariety = 300
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo
$Py = Join-Path $Repo ".venv\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"
$Stamp = Get-Date -Format "yyyyMMdd-HHmmss"

if ($DryRun) {
    # scratch copy so a dry run never touches the real data
    $Scratch = Join-Path $env:TEMP "pii_offpeak_dry_$Stamp"
    New-Item -ItemType Directory -Force $Scratch | Out-Null
    foreach ($d in "sources", "generated", "validated") {
        Copy-Item -Recurse (Join-Path $Repo "data\$d") (Join-Path $Scratch $d)
    }
    $env:PII_DATA_ROOT = $Scratch
    $DataRoot = $Scratch
} else {
    $DataRoot = Join-Path $Repo "data"
}
$LogDir = Join-Path $DataRoot "logs"
New-Item -ItemType Directory -Force $LogDir | Out-Null
$Log = Join-Path $LogDir "offpeak_run_$Stamp.log"
Start-Transcript -Path $Log | Out-Null

function Step([string]$Title, [string[]]$PyArgs) {
    Write-Host ""
    Write-Host ("=== {0}  [{1}]" -f $Title, (Get-Date -Format "HH:mm:ss"))
    & $Py @PyArgs
    if ($LASTEXITCODE -ne 0) { throw "step failed ($LASTEXITCODE): $Title" }
}

try {
    # 0. peak-hour guard (DeepSeek peak = 01:00-04:00 and 06:00-10:00 UTC, Mon-Fri)
    $utc = (Get-Date).ToUniversalTime()
    $mins = $utc.Hour * 60 + $utc.Minute
    $weekday = $utc.DayOfWeek -notin @([DayOfWeek]::Saturday, [DayOfWeek]::Sunday)
    $peak = $weekday -and (($mins -ge 60 -and $mins -lt 240) -or ($mins -ge 360 -and $mins -lt 600))
    if ($peak -and -not $Force -and -not $DryRun) {
        throw "DeepSeek peak hours now (Sri Lanka 06:30-09:30 / 11:30-15:30 Mon-Fri). Re-run after 15:30 or use -Force."
    }
    $Models = "translator=deepseek:deepseek-flash,codemixer=deepseek:deepseek-flash,inserter=deepseek:deepseek-flash"
    $Mode = @(); if ($DryRun) { $Mode = @("--dry-run") }

    # 1. backup (real run only)
    if (-not $DryRun) {
        $Backup = Join-Path $DataRoot "backup_pre_offpeak_$Stamp"
        New-Item -ItemType Directory -Force $Backup | Out-Null
        foreach ($d in "generated", "validated", "splits") {
            Copy-Item -Recurse (Join-Path $DataRoot $d) (Join-Path $Backup $d)
        }
        Write-Host "backup: $Backup"

        # 2. live balance -> budget
        Step "sync DeepSeek balance" @("-m", "src.llm.cost", "--sync-deepseek")
        $bal = [double](& $Py -c "from src.llm.cost import deepseek_balance; print(deepseek_balance())")
        if ($bal -lt $MinBalance) { throw "DeepSeek balance `$$bal is below `$$MinBalance. Top up first, then re-run." }
    }

    # 3-5. paid generation (DeepSeek, thinking disabled via role_extra)
    Step "Nemotron: ID numbers (NIC, TIN) and IP addresses" (@("-m", "src.translate.pipeline", "--source", "nemotron",
        "--new", "$NemotronNew", "--labels", "ID_NUMBER,IP_ADDRESS", "--batch-size", "6", "--workers", "8",
        "--models", $Models, "--min-budget", "0.5") + $Mode)
    Step "WildChat: remaining local prompts" (@("-m", "src.translate.pipeline", "--source", "wildchat",
        "--new", "$WildchatNew", "--batch-size", "6", "--workers", "8", "--models", $Models, "--min-budget", "0.5") + $Mode)
    Step "Tamil code-mixed hard negatives" (@("-m", "src.sl_gen.negatives", "--tamil-mix", "--n", "$TamilNegPerVariety") + $Mode)

    # 6-7. free (paths follow the data root, so a dry run stays in its scratch copy)
    $Gen = Join-Path $DataRoot "generated\sri_lankan"
    $Val = Join-Path $DataRoot "validated\sri_lankan"
    $Spl = Join-Path $DataRoot "splits\sri_lankan"
    Step "re-fill with held-out name pools" @("-m", "src.translate.refill", $Gen, "--name-pools")
    Step "checks" @("-m", "src.validate.checks", $Gen)
    Step "splits" @("-m", "src.pii_data.split", $Val, "--out", $Spl)
    Step "validator" @("-m", "src.pii_data", (Join-Path $Spl "train.jsonl"), (Join-Path $Spl "dev.jsonl"),
        (Join-Path $Spl "test.jsonl"))
    Step "leakage report" @("-m", "src.pii_data.leakage", $Spl)
    Step "cost report" @("-m", "src.llm.cost")
    if (-not $DryRun) {
        $after = & $Py -c "from src.llm.cost import deepseek_balance; print(deepseek_balance())"
        Write-Host "DeepSeek balance after the run: `$$after"
    }
    Write-Host ""
    Write-Host "DONE. Log: $Log"
}
catch {
    Write-Host ""
    Write-Host "STOPPED: $_"
    Write-Host "Log: $Log"
    Stop-Transcript | Out-Null
    exit 1
}
Stop-Transcript | Out-Null
