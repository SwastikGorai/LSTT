# Build a self-contained LSTT app distribution (no model bundled):
#   dist\LSTT\LSTT.exe           runnable folder (Python runtime + native Vulkan DLLs)
#   dist\LSTTSetup-<version>.exe per-user installer (when Inno Setup ISCC is available)
# The GGUF model is NOT shipped: on first run the app downloads the official Q8_0 GGUF into
# %LOCALAPPDATA%\lstt\models or lets the user point at any .gguf (e.g. a fine-tuned model).
# Requirements: uv, Python 3.14, transcribe-native-windows-x86_64-cpu-vulkan\, optionally
# Inno Setup 6 (ISCC.exe).
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$iscc = @(
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) {
    $cmd = Get-Command iscc.exe -ErrorAction SilentlyContinue
    if ($cmd) { $iscc = $cmd.Source }
}

$native = Join-Path $root 'transcribe-native-windows-x86_64-cpu-vulkan'
if (-not (Test-Path (Join-Path $native 'transcribe.dll'))) { throw "Missing native runtime: $native" }

uv sync
uv run python packaging/make_icon.py
uv run pyinstaller packaging/lstt.spec --noconfirm --distpath dist --workpath build/pyinstaller
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed ($LASTEXITCODE)" }

$dist = Join-Path $root 'dist\LSTT'
$nativeDest = Join-Path $dist 'transcribe-native-windows-x86_64-cpu-vulkan'
if (Test-Path $nativeDest) { Remove-Item $nativeDest -Recurse -Force }
Copy-Item $native $nativeDest -Recurse

if ($iscc) {
    & $iscc (Join-Path $root 'packaging\lstt.iss')
    if ($LASTEXITCODE -ne 0) { throw "ISCC failed ($LASTEXITCODE)" }
    Write-Host 'Built dist\LSTT\ and dist\LSTTSetup-0.1.0.exe'
} else {
    Write-Warning 'ISCC.exe (Inno Setup 6) not found; skipped installer. dist\LSTT\LSTT.exe is runnable as-is.'
}
