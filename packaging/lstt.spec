# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for the LSTT tray app. Build via packaging/build_windows.ps1:
# it generates build/lstt.ico, runs PyInstaller, then stages the native runtime + custom
# engine (engine\lstt_engine.exe + engine\shaders\*.spv) next to dist/LSTT/LSTT.exe (where
# lstt.config.ROOT points when frozen). The GGUF model is not bundled; it lives in
# %LOCALAPPDATA%\lstt\models or wherever config model_path points.
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent
ICON = ROOT / "build" / "lstt.ico"

a = Analysis(
    [str(ROOT / "src" / "lstt" / "__main__.py")],
    pathex=[str(ROOT / "src")],
    binaries=[],
    datas=[],
    hiddenimports=[
        "pystray._win32",
        "pynput.keyboard._win32",
        "pynput.mouse._win32",
        "PIL._tkinter_finder",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # The app always loads the bundled transcribe.dll via TRANSCRIBE_LIBRARY, so the
    # provider wheel's duplicate native DLLs are not needed.
    excludes=["transcribe_cpp_native"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="LSTT",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ICON) if ICON.exists() else None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="LSTT",
)
