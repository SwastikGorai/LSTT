# Build the standalone LSTT app:
#   dist\LSTT\LSTT.exe + dist\LSTT\engine\{lstt_engine.exe,shaders\*.spv}
#   + dist\LSTT\transcribe-native-windows-x86_64-cpu-vulkan\ (transcribe.cpp fallback DLLs)
# Requires the Blood toolchain (blood on PATH) and a built custom engine (uv run python engine\build.py).
# Optionally builds dist\LSTTSetup-<version>.exe with Inno Setup 6 when ISCC.exe and the icon exist.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$dist = Join-Path $root 'dist\LSTT'
New-Item -ItemType Directory -Force $dist | Out-Null

blood check
if ($LASTEXITCODE -ne 0) { throw "blood check failed ($LASTEXITCODE)" }
blood test
if ($LASTEXITCODE -ne 0) { throw "blood test failed ($LASTEXITCODE)" }
blood build lstt.main -o (Join-Path $dist 'LSTT.exe')
if ($LASTEXITCODE -ne 0) { throw "blood build failed ($LASTEXITCODE)" }

$engineExe = Join-Path $root 'engine\build\lstt_engine.exe'
$engineShaders = Join-Path $root 'engine\build\shaders'
if (-not (Test-Path $engineExe)) { throw "Missing custom engine build (run: uv run python engine\build.py)" }
$engineDest = Join-Path $dist 'engine'
if (Test-Path $engineDest) { Remove-Item $engineDest -Recurse -Force }
New-Item -ItemType Directory -Force -Path (Join-Path $engineDest 'shaders') | Out-Null
Copy-Item $engineExe (Join-Path $engineDest 'lstt_engine.exe')
Copy-Item (Join-Path $engineShaders '*.spv') (Join-Path $engineDest 'shaders')

$native = Join-Path $root 'transcribe-native-windows-x86_64-cpu-vulkan'
$licenses = Join-Path $native 'licenses'
if (-not (Test-Path (Join-Path $native 'transcribe.dll'))) {
    $native = (uv run --quiet python -c "import pathlib, transcribe_cpp_native; print(pathlib.Path(transcribe_cpp_native.__file__).parent / '_native')").Trim()
    $licenses = (uv run --quiet python -c "import pathlib, transcribe_cpp_native; print(next(pathlib.Path(transcribe_cpp_native.__file__).parents[1].glob('transcribe_cpp_native-*.dist-info')) / 'licenses')").Trim()
    if (-not (Test-Path (Join-Path $native 'transcribe.dll'))) { throw "Missing transcribe.cpp native runtime DLLs" }
}
$nativeDest = Join-Path $dist 'transcribe-native-windows-x86_64-cpu-vulkan'
if (Test-Path $nativeDest) { Remove-Item $nativeDest -Recurse -Force }
Copy-Item $native $nativeDest -Recurse
if ((Test-Path $licenses) -and -not (Test-Path (Join-Path $nativeDest 'licenses'))) {
    Copy-Item $licenses (Join-Path $nativeDest 'licenses') -Recurse
}

$iscc = @(
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
$icon = Join-Path $root 'build\lstt.ico'
if ($iscc -and (Test-Path $icon)) {
    & $iscc (Join-Path $root 'packaging\lstt.iss')
    if ($LASTEXITCODE -ne 0) { throw "ISCC failed ($LASTEXITCODE)" }
    Write-Host 'Built dist\LSTT\ and dist\LSTTSetup-0.1.0.exe'
} else {
    Write-Warning 'Installer skipped (need ISCC.exe and build\lstt.ico). dist\LSTT\LSTT.exe is runnable as-is.'
}
