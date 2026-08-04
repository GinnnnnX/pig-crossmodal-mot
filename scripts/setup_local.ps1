param(
    [string]$PythonVersion = "3.10",
    [switch]$InstallTorch,
    [ValidateSet("cu128", "cu126", "cu118", "cpu")]
    [string]$TorchIndex = "cu128"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$venvDir = Join-Path $repoRoot ".venv"

if (-not (Test-Path -LiteralPath $venvDir)) {
    & py "-$PythonVersion" -m venv $venvDir
}

$python = Join-Path $venvDir "Scripts\python.exe"
& $python -m pip install --upgrade pip

if ($InstallTorch) {
    if ($TorchIndex -eq "cpu") {
        & $python -m pip install --upgrade torch torchvision
    }
    else {
        & $python -m pip install --upgrade torch torchvision --index-url "https://download.pytorch.org/whl/$TorchIndex"
    }
}

& $python -m pip install --editable "$repoRoot[trackers,evaluation,dev]"
& $python -m pip check
& $python -m pigmot doctor

Write-Host "PyCharm interpreter: $python"
