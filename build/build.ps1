<#
Build the Windows application.

  powershell -ExecutionPolicy Bypass -File .\build\build.ps1
      Full build -> .\dist\PlateRecognition\PlateRecognition.exe

  powershell -ExecutionPolicy Bypass -File .\build\build.ps1 -ExeOnly
      Refresh only the executable -> .\.build\exe_only\PlateRecognition.exe
      Reuses an existing _internal folder with the matching third-party
      runtime (torch, OpenCV, Tk, ...).
#>
param(
    [switch]$ExeOnly,
    [switch]$NoClean,
    [switch]$Console
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    throw "Python was not found. Install Python 3.12 and make sure it is on PATH."
}
$pythonExe = $python.Source

& $pythonExe -c "import PyInstaller" 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller was not found. Run: python -m pip install pyinstaller"
}

if ($Console) {
    $env:PLATE_BUILD_CONSOLE = "1"
} else {
    $env:PLATE_BUILD_CONSOLE = "0"
}

if ($ExeOnly) {
    $env:PLATE_BUILD_EXE_ONLY = "1"
    $dist = Join-Path $root ".build\exe_only"
    $work = Join-Path $root ".build\work_exe"
} else {
    $env:PLATE_BUILD_EXE_ONLY = "0"
    $dist = Join-Path $root "dist"
    $work = Join-Path $root "build\work"
}

New-Item -ItemType Directory -Force $dist, $work | Out-Null
$spec = Join-Path $PSScriptRoot "plate_recognition.spec"
$pyiArgs = @(
    "-m", "PyInstaller",
    "--noconfirm",
    "--distpath", $dist,
    "--workpath", $work
)
if (-not $NoClean) {
    $pyiArgs += "--clean"
}
$pyiArgs += $spec

Write-Host "Running: python $($pyiArgs -join ' ')"
& $pythonExe @pyiArgs
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed (exit code $LASTEXITCODE)"
}

if ($ExeOnly) {
    $built = Get-ChildItem -Path $work -Recurse -Filter "PlateRecognition.exe" -File |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    if (-not $built) {
        throw "PyInstaller finished but PlateRecognition.exe was not found under $work"
    }
    $target = Join-Path $dist "PlateRecognition.exe"
    Copy-Item -Force $built.FullName $target
    Write-Host "Built: $target"
    Write-Host "Place this exe next to the existing _internal folder."
} else {
    Write-Host "Built: $dist\PlateRecognition\PlateRecognition.exe"
}
exit 0
