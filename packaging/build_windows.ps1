# Build a model-free LSTT distribution:
#   dist\LSTT\LSTT.exe            portable folder (Python runtime + native Vulkan DLLs)
#   dist\LSTTSetup-<version>.exe  per-user installer (when Inno Setup ISCC is available)
# Requires uv, Python 3.14, and optionally Inno Setup 6 (ISCC.exe).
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

uv sync
if ($LASTEXITCODE -ne 0) { throw "uv sync failed ($LASTEXITCODE)" }
uv run --quiet python packaging/make_icon.py
if ($LASTEXITCODE -ne 0) { throw "Icon generation failed ($LASTEXITCODE)" }

$native = Join-Path $root 'transcribe-native-windows-x86_64-cpu-vulkan'
$licenses = Join-Path $native 'licenses'
if (-not (Test-Path (Join-Path $native 'transcribe.dll'))) {
    $native = (uv run --quiet python -c "import pathlib, transcribe_cpp_native; print(pathlib.Path(transcribe_cpp_native.__file__).parent / '_native')").Trim()
    $licenses = (uv run --quiet python -c "import pathlib, transcribe_cpp_native; print(next(pathlib.Path(transcribe_cpp_native.__file__).parents[1].glob('transcribe_cpp_native-*.dist-info')) / 'licenses')").Trim()
    if (-not (Test-Path (Join-Path $native 'transcribe.dll'))) { throw "Missing transcribe.cpp native runtime DLLs" }
}

uv run pyinstaller packaging/lstt.spec --noconfirm --distpath dist --workpath build/pyinstaller
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed ($LASTEXITCODE)" }

$dist = Join-Path $root 'dist\LSTT'
$nativeDest = Join-Path $dist 'transcribe-native-windows-x86_64-cpu-vulkan'
if (Test-Path $nativeDest) { Remove-Item $nativeDest -Recurse -Force }
Copy-Item $native $nativeDest -Recurse
if ((Test-Path $licenses) -and -not (Test-Path (Join-Path $nativeDest 'licenses'))) {
    Copy-Item $licenses (Join-Path $nativeDest 'licenses') -Recurse
}

$engineExe = Join-Path $root 'engine\build\lstt_engine.exe'
$engineShaders = Join-Path $root 'engine\build\shaders'
if (-not (Test-Path $engineExe)) { throw "Missing custom engine build (run: uv run python engine\build.py)" }
$engineDest = Join-Path $dist 'engine'
if (Test-Path $engineDest) { Remove-Item $engineDest -Recurse -Force }
New-Item -ItemType Directory -Force -Path (Join-Path $engineDest 'shaders') | Out-Null
Copy-Item $engineExe (Join-Path $engineDest 'lstt_engine.exe')
Copy-Item (Join-Path $engineShaders '*.spv') (Join-Path $engineDest 'shaders')

if ($iscc) {
    & $iscc (Join-Path $root 'packaging\lstt.iss')
    if ($LASTEXITCODE -ne 0) { throw "ISCC failed ($LASTEXITCODE)" }
    Write-Host 'Built dist\LSTT\ and dist\LSTTSetup-0.1.0.exe'
} else {
    Write-Warning 'ISCC.exe (Inno Setup 6) not found; skipped installer. dist\LSTT\LSTT.exe is runnable as-is.'
}
