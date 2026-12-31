# engine/

Standalone C++20/Vulkan 1.3 inference engine for the Cohere Transcribe 2.0 Nano Q8_0 GGUF:
CPU log-mel frontend, 3-stage conv subsampling, 24-layer conformer encoder, encoder-decoder
projection, 4-layer GQA decoder (self-attention KV cache, cross-attention over encoder frames,
SwiGLU MLP), tied Q8_0 LM head, greedy argmax loop, and tokenizer decode.

Supports single English utterances up to ~41 s (T <= 512), with no timestamp heads or long-form
chunking. Model weights are external; the app supplies the GGUF path.

## Build

Requires the Vulkan SDK (`glslc`, headers, `vulkan-1.lib`; `VULKAN_SDK` or `--sdk`) and MinGW-w64
g++ (MSYS2; `--cxx` or `CXX`):

```powershell
uv run python engine/build.py
```

Outputs `engine/build/shaders/*.spv` and `engine/build/lstt_engine.exe`.

## Run

```powershell
engine\build\lstt_engine.exe --model <gguf> --wav <16k-mono.wav> --decode --style verbatim
```

Options:

- `--decode`: run decoder, greedy loop, and tokenizer
- `--style verbatim|clean`: prompt style token
- `--f32-gemm`: use f32-activation GEMM instead of the Q8xQ8 int8-dot path
- `--ref <dir>`: compare encoder tensors against transcribe.cpp dumps (`--tol`, default 0.15)
- `--profile`: per-dispatch GPU timestamps; `--runs N`, `--device <substr>`, `--shaders <dir>`
- `--timing-json <path>` / `--timing-runs N`: write stage timing summary
- `--pipe-info`: print driver pipeline executable properties
- `--serve`: persistent JSON-line process for the tray app

`--serve` loads the model once and reads `<style>\t<wav path>` lines (16 kHz mono s16 or f32 WAV)
from stdin, replying with JSON containing `ok`, `text`, and stage timings. Send `cancel` to abort
the current decode or `quit` to exit. The Python tooling wrapper is `src/lstt/engine.py`.
