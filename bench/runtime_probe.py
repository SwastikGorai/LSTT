"""Probe the local transcribe.cpp runtime: library path, backends, model capabilities."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bench._native as _native  # noqa: F401
import transcribe_cpp

print("version:", transcribe_cpp.__version__, "native_version:", transcribe_cpp.native_version(),
      "native_commit:", transcribe_cpp.native_commit())
print("library_path:", transcribe_cpp.library_path())
print("provider:", transcribe_cpp.native_provider())
for b in ("cpu", "vulkan", "cuda"):
    print(f"backend_available({b!r}) =", transcribe_cpp.backend_available(b))
print("registered backends/devices:")
for d in transcribe_cpp.backends():
    print("  ", d)
for gguf in sys.argv[1:]:
    print(f"\n== metadata_only model: {gguf} ==")
    m = transcribe_cpp.Model(gguf, backend="cpu", metadata_only=True)
    print("  arch:", m.arch, "| variant:", m.variant)
    caps = m.capabilities
    print("  capabilities:", caps)
    for f in ["initial_prompt", "temperature_fallback", "long_form", "cancellation", "pnc", "itn",
              "diarization", "vocabulary", "context_prompt", "instruct", "transcript_prefix", "transcript_style"]:
        print(f"  supports({f}) = {m.supports(f)}")
    m.close()
