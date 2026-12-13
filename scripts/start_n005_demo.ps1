param(
    [Parameter(Mandatory)][string]$Stage1Checkpoint,
    [Parameter(Mandatory)][string]$Stage2Checkpoint,
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
$env:VPP_STAGE1_CHECKPOINT = (Resolve-Path -LiteralPath $Stage1Checkpoint).Path
$env:VPP_STAGE2_CHECKPOINT = (Resolve-Path -LiteralPath $Stage2Checkpoint).Path
$env:PYTHONUTF8 = '1'

Push-Location (Join-Path $PSScriptRoot '..')
try {
    & $Python -m uvicorn algorithms.voiceprint_protection.service:app --host 127.0.0.1 --port 8000
    if ($LASTEXITCODE -ne 0) { throw "N005 服务退出，状态码 $LASTEXITCODE" }
} finally {
    Pop-Location
}
