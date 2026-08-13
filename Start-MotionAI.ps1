[CmdletBinding()]
param(
    [ValidateRange(1024, 65535)]
    [int]$Port = 7860
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$MotionAIExecutable = Join-Path $ProjectRoot ".venv\Scripts\motionai.exe"

if (-not (Test-Path -LiteralPath $MotionAIExecutable)) {
    throw "MotionAI virtual environment was not found at $MotionAIExecutable"
}

Push-Location $ProjectRoot
try {
    Write-Host "Starting MotionAI at http://127.0.0.1:$Port"
    Write-Host "Press Ctrl+C to stop the application."
    & $MotionAIExecutable app --port $Port
}
finally {
    Pop-Location
}

