"""Load the local prebuilt transcribe.dll (not the wheel-bundled copy).

Set TRANSCRIBE_LIBRARY + add_dll_directory BEFORE importing transcribe_cpp,
so transcribe.dll, ggml-vulkan.dll and the per-arch CPU backend DLLs resolve
from transcribe-native-windows-x86_64-cpu-vulkan/.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NATIVE_DIR = ROOT / "transcribe-native-windows-x86_64-cpu-vulkan"

os.environ["TRANSCRIBE_LIBRARY"] = str(NATIVE_DIR / "transcribe.dll")
_dll_dir = os.add_dll_directory(str(NATIVE_DIR))

import transcribe_cpp  # noqa: E402

assert Path(transcribe_cpp.library_path()) == NATIVE_DIR / "transcribe.dll", transcribe_cpp.library_path()
