param(
    [ValidateSet('ping','check','probe','sweep','main','stress','overlays','report','all')]
    [string]$Step = 'ping'
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$configPath = Join-Path $repoRoot '.env'
if (Test-Path -LiteralPath $configPath) {
    foreach ($line in Get-Content -LiteralPath $configPath) {
        if ($line -match '^(VLM_BASE_URL|VLM_API_KEY)=(.*)$') {
            [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
        }
    }
}
if ($Step -in @('ping','probe','sweep','main','stress','all')) {
    if (-not $env:VLM_BASE_URL -or -not $env:VLM_API_KEY) {
        throw 'Chưa có endpoint. Cấu hình VLM_BASE_URL và VLM_API_KEY trong biến môi trường hoặc .env được gitignore.'
    }
}
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
Push-Location -LiteralPath $repoRoot
try {
    & (Join-Path $repoRoot '.venv\Scripts\python.exe') 'src/run_lab.py' $Step
    if ($LASTEXITCODE -ne 0) { throw "run_lab $Step failed (exit $LASTEXITCODE)." }
} finally {
    Pop-Location
}
