param(
    [string]$PythonVersion = "3.10",
    [switch]$InstallTorch,
    [ValidateSet("cu128", "cu126", "cu118", "cpu")]
    [string]$TorchIndex = "cu128",
    [string]$Proxy = "http://127.0.0.1:7897"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$venvDir = Join-Path $repoRoot ".venv"

if ($Proxy) {
    $env:HTTP_PROXY = $Proxy
    $env:HTTPS_PROXY = $Proxy
}

function Invoke-Pip {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Arguments)
    & $python -m pip @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "pip failed: $($Arguments -join ' ')"
    }
}

if (-not (Test-Path -LiteralPath $venvDir)) {
    & py "-$PythonVersion" -m venv $venvDir
}

$python = Join-Path $venvDir "Scripts\python.exe"
Invoke-Pip install --upgrade pip setuptools wheel

if ($InstallTorch) {
    if ($TorchIndex -eq "cpu") {
        Invoke-Pip install --upgrade torch torchvision
    }
    else {
        Invoke-Pip install --upgrade torch torchvision --index-url "https://download.pytorch.org/whl/$TorchIndex"
    }
}

Invoke-Pip install --editable "$repoRoot[trackers,evaluation,dev]"
& $python -m pip check
if ($LASTEXITCODE -ne 0) { throw "pip check failed" }
& $python -m pigmot doctor
if ($LASTEXITCODE -ne 0) { throw "pigmot doctor failed" }

Write-Host "PyCharm interpreter: $python"
