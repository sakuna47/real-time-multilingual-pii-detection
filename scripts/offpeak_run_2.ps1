# Off-peak DeepSeek run 2 (2026-11-27): closes dataset issues 17-20, then rebuilds checks and splits and
# runs the gates (python -m src.pii_data.leakage --gate). Run 1 (2026-11-26) is scripts\offpeak_run.ps1.
#
#   powershell -ExecutionPolicy Bypass -File scripts\offpeak_run_2.ps1            # real run
#   powershell -ExecutionPolicy Bypass -File scripts\offpeak_run_2.ps1 -DryRun    # offline, scratch data root
#
# Before the run (free, already done on 2026-11-27): 5 WildChat shards (7,646 prompts) and the full
# Nemotron-PII imported into data/sources (backup of the old sources: data/backup_sources_20261127).
#
# Steps (each logged; the script stops at the first failure, except the final gate, which only reports):
#   0. refuse to start in DeepSeek peak hours (Sri Lanka time, Mon-Fri 06:30-09:30 and 11:30-15:30) unless -Force
#   1. back up data/generated, data/validated, data/splits
#   2. read the live DeepSeek balance into configs/llm.toml; stop if below -MinBalance
#   3. paid  #19: WildChat prompts about passports / visas / driving licences (inserter adds PASSPORT, DRIVING_LICENCE)
#   4. paid  #18: more WildChat prompts (real chat-prompt style)
#   5. paid  #19: Nemotron records with rare types: tax ids (TIN) + IP, passwords, bank accounts, usernames
#      (optional, -IncludeAI4Privacy) AI4Privacy rows with passport / driving-licence numbers. Off by default:
#      AI4Privacy's licence forbids sharing derivative works, so these records could not be published.
#   6. paid  #20: more Tamil code-mixed hard negatives (ta-en, ta-rom)
#   7. free  #20: validate/test negatives get held-out wordings (reviewed ones too: they go back to review)
#   8. free  #17: re-fill with held-out name pools, then re-draw every validate/test value seen in train
#   9. free: checks -> splits -> validator -> leakage report + gates -> cost report
# The pipeline's own budget guard stops between chunks if the estimated balance falls below $0.50.

param(
    [switch]$DryRun,
    [switch]$Force,
    [double]$MinBalance = 1.50,
    [int]$WildchatIdNew = 200,
    [int]$WildchatNew = 4300,
    [int]$NemotronIdNew = 600,
    [switch]$IncludeAI4Privacy,
    [int]$AI4PrivacyNew = 1000,
    [int]$NemotronPasswordNew = 900,
    [int]$NemotronBankNew = 1600,
    [int]$NemotronUsernameNew = 600,
    [int]$TamilNegPerVariety = 350
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo
$Py = Join-Path $Repo ".venv\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"
$Stamp = Get-Date -Format "yyyyMMdd-HHmmss"

if ($DryRun) {
    # scratch copy so a dry run never touches the real data
    $Scratch = Join-Path $env:TEMP "pii_offpeak2_dry_$Stamp"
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
$Log = Join-Path $LogDir "offpeak_run2_$Stamp.log"
Start-Transcript -Path $Log | Out-Null

function Step([string]$Title, [string[]]$PyArgs) {
    Write-Host ""
    Write-Host ("=== {0}  [{1}]" -f $Title, (Get-Date -Format "HH:mm:ss"))
    & $Py @PyArgs
    if ($LASTEXITCODE -ne 0) { throw "step failed ($LASTEXITCODE): $Title" }
}

# paid step: re-read the live DeepSeek balance first, so the pipeline's budget guard works from the real
# balance (its own running estimate is about twice the real off-peak spend)
function Paid([string]$Title, [string[]]$PyArgs) {
    if (-not $DryRun) {
        & $Py -m src.llm.cost --sync-deepseek
        if ($LASTEXITCODE -ne 0) { throw "balance sync failed before: $Title" }
    }
    Step $Title $PyArgs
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
    $Common = @("--batch-size", "6", "--workers", "8", "--models", $Models, "--min-budget", "0.5")

    # 1. backup (real run only)
    if (-not $DryRun) {
        $Backup = Join-Path $DataRoot "backup_pre_offpeak2_$Stamp"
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

    # 3-6. paid generation (DeepSeek, thinking disabled via role_extra)
    $IdWords = "passport|visa|embassy|immigration|driv(?:er|ing)'?s? licen[cs]e|licen[cs]e number|identity card|national id"
    Paid "WildChat: passport / visa / licence prompts" (@("-m", "src.translate.pipeline", "--source", "wildchat",
        "--new", "$WildchatIdNew", "--match", $IdWords) + $Common + $Mode)
    Paid "WildChat: more real prompts" (@("-m", "src.translate.pipeline", "--source", "wildchat",
        "--new", "$WildchatNew") + $Common + $Mode)
    Paid "Nemotron: tax ids (TIN) and IP addresses" (@("-m", "src.translate.pipeline", "--source", "nemotron",
        "--new", "$NemotronIdNew", "--labels", "ID_NUMBER:OTHER,IP_ADDRESS") + $Common + $Mode)
    if ($IncludeAI4Privacy) {
        Paid "AI4Privacy: passport and driving-licence numbers" (@("-m", "src.translate.pipeline", "--source",
            "ai4privacy", "--new", "$AI4PrivacyNew") + $Common + $Mode)
    }
    Paid "Nemotron: passwords" (@("-m", "src.translate.pipeline", "--source", "nemotron",
        "--new", "$NemotronPasswordNew", "--labels", "PASSWORD") + $Common + $Mode)
    Paid "Nemotron: bank accounts" (@("-m", "src.translate.pipeline", "--source", "nemotron",
        "--new", "$NemotronBankNew", "--labels", "BANK_ACCOUNT") + $Common + $Mode)
    Paid "Nemotron: usernames" (@("-m", "src.translate.pipeline", "--source", "nemotron",
        "--new", "$NemotronUsernameNew", "--labels", "USERNAME") + $Common + $Mode)
    Paid "Tamil code-mixed hard negatives" (@("-m", "src.sl_gen.negatives", "--tamil-mix", "--n", "$TamilNegPerVariety") + $Mode)

    # 7-9. free (paths follow the data root, so a dry run stays in its scratch copy)
    $Gen = Join-Path $DataRoot "generated\sri_lankan"
    $Val = Join-Path $DataRoot "validated\sri_lankan"
    $Spl = Join-Path $DataRoot "splits\sri_lankan"
    Step "held-out wordings for validate/test negatives" @("-m", "src.sl_gen.negatives", "--rewrite-heldout",
        "--include-reviewed")
    Step "re-fill: name pools + no validate/test value seen in train" @("-m", "src.translate.refill", $Gen,
        "--name-pools", "--avoid-train-values", "--resample-reviewed")
    Step "checks" @("-m", "src.validate.checks", $Gen)
    Step "splits" @("-m", "src.pii_data.split", $Val, "--out", $Spl)
    Step "validator" @("-m", "src.pii_data", (Join-Path $Spl "train.jsonl"), (Join-Path $Spl "dev.jsonl"),
        (Join-Path $Spl "test.jsonl"))
    Step "cost report" @("-m", "src.llm.cost")
    if (-not $DryRun) {
        $after = & $Py -c "from src.llm.cost import deepseek_balance; print(deepseek_balance())"
        Write-Host "DeepSeek balance after the run: `$$after"
    }
    Write-Host ""
    Write-Host ("=== leakage report + gates (issues 17-20)  [{0}]" -f (Get-Date -Format "HH:mm:ss"))
    & $Py -m src.pii_data.leakage $Spl --gate
    $gateOk = ($LASTEXITCODE -eq 0)
    Write-Host ""
    if ($gateOk) { Write-Host "DONE. All dataset targets met. Log: $Log" }
    else { Write-Host "DONE, but some targets are NOT MET (see GATES above). Data is saved. Log: $Log" }
}
catch {
    Write-Host ""
    Write-Host "STOPPED: $_"
    Write-Host "Log: $Log"
    Stop-Transcript | Out-Null
    exit 1
}
Stop-Transcript | Out-Null
