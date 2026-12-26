# 02 — Reproducible Baseline

Runner: local `transcribe-native-windows-x86_64-cpu-vulkan/transcribe.dll` (contract 0.6.0,
hash `bbf5386cbd965136`) loaded through the `transcribe-cpp` 0.6.0 Python binding.
`bench/_native.py` sets `TRANSCRIBE_LIBRARY` and calls `os.add_dll_directory()` on the local folder
**before** importing `transcribe_cpp` (verified: `library_path()` points at the local DLL, not the
wheel-bundled copy).

Raw results: `results/baseline_raw.json` (all runs + VRAM CSVs + cold probes + failure fixtures),
`results/baseline_summary.json`, `results/runs/*.json|csv|log`.

## Commands

```powershell
# audio conversion (originals untouched; stays inside gitignored recordings/)
ffmpeg -y -v error -i "recordings\Recording.m4a" -ar 16000 -ac 1 -c:a pcm_s16le recordings\wav16k\Recording.wav
# …same for Recording (2|3|4).m4a → Recording_2|3|4.wav

uv run python bench/make_fixtures.py                      # TEST_* wavs inside recordings/wav16k/
uv run python bench/run_baseline.py --suite vulkan_verbatim   # 2 fresh processes × 4 clips × {F16,Q8_0}, 7 timed runs each
uv run python bench/run_baseline.py --suite vulkan_word       # timestamps="word", 5 timed runs
uv run python bench/run_baseline.py --suite vulkan_clean      # transcript_style="clean", 3 timed runs
uv run python bench/run_baseline.py --suite cpu               # backend=cpu, n_threads=6 (physical cores), 5 timed runs
uv run python bench/analyze_baseline.py                   # → results/baseline_raw.json + summary tables
```

Each worker (`bench/worker.py`) is a fresh process: load model → one **cold first run** → 1 warmup → N
timed runs; reports `wall_ms` and the runtime's `Result.timings` (`mel_ms`, `encode_ms`, `decode_ms`) per
run. For Vulkan, `bench/vram_sampler.ps1` samples Windows `GPU Adapter Memory` / `GPU Process Memory`
(`Dedicated Usage`, `Shared Usage`) at ~10 ms (actually ~30–60 ms) for the worker PID and the adapter LUID
from the worker's own `pid_<pid>_luid_…` instance. That LUID (`luid_0x00000000_0x0001D37B_phys_0`) is the
Radeon RX 5500M (the other real adapter is `…1BB36`); cross-checked against `ggml` `memory_free`.

Baseline profile: `language="en"`, `timestamps="none"` (except word-timestamps experiment),
`transcript_style="verbatim"`, backend Vulkan device `Vulkan0` (RX 5500M) or `cpu` (threads = 6).
GEMM/Q8 shapes etc. are in `results/model_breakdown.json` and `docs/01_findings.md`.

## Eval pack

| Clip | WAV | Duration | Ground truth (`recordingTests.txt`) | F16 output match |
|---|---|---:|---|---|
| `Recording.m4a` | `Recording.wav` | 34.816 s | script 1 (FastAPI/PostgreSQL/Bengaluru/₹45,000/Rohan…) | WER 0.1176 (8 errors/68 words) |
| `Recording (2).m4a` | `Recording_2.wav` | 4.672 s | script 2 "Run the Docker build with Vulkan enabled." | exact |
| `Recording (3).m4a` | `Recording_3.wav` | 9.152 s | script 3 "**Umm, basically** check if the Polars CSV script handles two lakh rows… Mumbai… Priya…" | WER 0.125 (3/24) |
| `Recording (4).m4a` | `Recording_4.wav` | 19.392 s | script 4 (JWT/Nginx/504/QA/v2.4.1/SQLite/S3) | WER 0.1087 (5/46) |

- Pairing confirmed by F16 transcription: each clip's text matches its script (all four pairings are
  unambiguous). Original `.m4a` streams were already AAC 16 kHz mono.
- `recordingTests.txt` **does retain** the filler: script 3 reads `"Umm, basically check if the Polars CSV
  script…"`. The model in **verbatim** mode emits `"Um, basically, check…"` (filler kept, spelled "Um");
  **clean** mode emits `"Basically, check…"` (drops "Um,").

---

## 1. Latency & throughput — Vulkan RX 5500M (dictation profile: en, verbatim, no timestamps)

Two fresh-process repeats per cell; warm stats over 14 timed runs (7 per process).

| Model | Clip | Audio s | Load med ms | Cold first-run med ms | Warm med ms | Warm P95 ms | mel ms | encode ms | decode ms | RTFx (med) | Peak VRAM MiB | Shared MiB | Peak RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F16 | Recording_2 | 4.67 | 1320.7 | 155.9 | **104.2** | 106.1 | 3.0 | 52.9 | 44.7 | 44.8 | 945.8 | 84.5 | 187.2 |
| F16 | Recording_3 | 9.15 | 1246.1 | 250.5 | **185.3** | 197.8 | 4.8 | 68.4 | 105.2 | 49.4 | 976.4 | 84.5 | 186.8 |
| F16 | Recording_4 | 19.39 | 1268.4 | 394.1 | **309.6** | 328.9 | 9.2 | 106.5 | 185.0 | 62.6 | 1047.5 | 84.5 | 187.4 |
| F16 | Recording | 34.82 | 1269.7 | 610.7 | **516.4** | 533.2 | 14.7 | 157.4 | 329.9 | 67.4 | 1154.1 | 84.5 | 191.1 |
| Q8_0 | Recording_2 | 4.67 | 815.1 | 153.6 | **98.3** | 100.3 | 3.0 | 55.9 | 36.3 | 47.5 | 549.0 | 84.5 | 186.6 |
| Q8_0 | Recording_3 | 9.15 | 767.8 | 213.0 | **161.1** | 176.3 | 4.9 | 71.8 | 80.4 | 56.8 | 579.9 | 84.5 | 187.1 |
| Q8_0 | Recording_4 | 19.39 | 784.0 | 340.0 | **268.7** | 291.4 | 8.8 | 107.6 | 144.8 | 72.2 | 651.2 | 84.5 | 187.5 |
| Q8_0 | Recording | 34.82 | 768.5 | 529.8 | **463.2** | 498.6 | 16.2 | 172.8 | 264.1 | 75.2 | 758.3 | 84.5 | 191.0 |

- Warm wall = full `session.run()` wall time; stage columns are the runtime's `Result.timings` (medians).
  `wall − (mel+encode+decode)` is 2.2–3.7% (3–14 ms host/copy/sync).
- **Q8_0 vs F16**: 5–11% faster warm wall, ~37–40% less peak VRAM (e.g. 758 vs 1154 MiB on the 34.8 s
  clip), identical text on every run.
- **First-ever run** (driver shader/pipeline cache completely cold, before any warm-up; from probes
  `results/probe_f16_r2.json`, `results/probe_q8_r2.json`, Recording_2):
  - F16: load 4306 ms, first run 3827 ms (mel 3.0, encode 2571, decode 1245 ms), then warm 101 ms.
  - Q8_0: load 2324 ms, first run 780 ms (mel 3.1, encode 383, decode 392 ms), then warm 94 ms.
  - After the driver cache warmed, fresh-process loads dropped to ~0.75–0.83 s (Q8_0) / ~1.2–1.35 s (F16)
    and cold first runs to 150–650 ms (extra ~45–100 ms over warm, from pipeline creation per process).
  - Driver shader cache was not cleared afterwards; a truly cold **disk** driver cache was not re-measured
    after this point (only the first-ever probes above).
- Warm spread (min–max over 14 runs): F16 102–107 / 177–204 / 305–334 / 504–537 ms; Q8_0 96–101 /
  159–180 / 265–298 / 450–512 ms.

## 2. CPU reference (6 physical threads, same clips, en/verbatim/none)

| Model | Clip | Load ms | First ms | Warm med ms | P95 ms | mel | encode | decode | RTFx | RSS peak MiB | Private peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8_0 | Recording_2 | 85.5 | 469.7 | 404.9 | 449.0 | 3.5 | 309.1 | 83.4 | 11.5 | 581.2 | 428.0 |
| Q8_0 | Recording_3 | 219.0 | 728.9 | 750.8 | 799.5 | 5.4 | 577.4 | 172.3 | 12.2 | 613.3 | 430.6 |
| Q8_0 | Recording_4 | 104.1 | 1533.1 | 1476.4 | 1551.6 | 8.9 | 1148.3 | 311.8 | 13.1 | 687.3 | 436.7 |
| Q8_0 | Recording | 538.6 | 2739.1 | 2625.8 | 2851.6 | 15.6 | 2048.8 | 545.2 | 13.3 | 796.7 | 444.3 |
| F16 | Recording_2 | 2658.4 | 632.3 | 648.0 | 666.7 | 3.0 | 438.0 | 187.2 | 7.2 | 2712.8 | 2117.0 |
| F16 | Recording_3 | 1280.6 | 1332.1 | 1337.9 | 1381.4 | 5.4 | 857.1 | 444.4 | 6.8 | 2757.2 | 2119.8 |
| F16 | Recording_4 | 1879.3 | 3727.6 | 2724.2 | 3376.8 | 9.9 | 1861.2 | 799.9 | 7.1 | 2902.3 | 2125.1 |
| F16 | Recording | 1263.8 | 4874.5 | 4871.2 | 4997.7 | 15.3 | 3377.3 | 1441.9 | 7.1 | 3119.7 | 2131.6 |

- CPU F16 is promoted to F32 at load (~2.1 GB private / 2.6–3.1 GB working set), matching upstream docs;
  CPU Q8_0 uses ~0.43–0.44 GB private, 0.58–0.80 GB working-set peak.
- Vulkan Q8_0 is **4.1–5.7× faster** than 6-thread CPU Q8_0 (98 vs 405 ms on 4.7 s clip; 463 vs 2626 ms
  on 34.8 s clip). F16 Vulkan is 6.2–9.4× faster than F16 CPU.
- Peak VRAM for Vulkan runs is the worker's `GPU Process Memory\Dedicated Usage` peak sampled during the
  fresh process; worker **shared** memory peak stays flat at 84.5 MiB for every clip (no spillover: it
  does not grow when scratch grows from 43 to 251 MiB). Adapter-total dedicated peaked at up to 2.49 GiB
  including the desktop session (~1.3–1.4 GiB idle).

## 3. VRAM / memory budget details (RX 5500M)

- `memory_free` delta after load equals weight bytes: **897.9 MiB** F16 (941,555,712 B) and **502.9 MiB**
  Q8_0 (527,368,192 B) — the runtime copies weights into device-local memory.
- Peak worker dedicated = weights + per-run scratch: F16 945.8→1154.1 MiB, Q8_0 549.0→758.3 MiB across
  4.67→34.82 s. Scratch is 48→256 MiB for F16 and 46→255 MiB for Q8_0; runtime log for 34.8 s:
  `sched buffer Vulkan0 -> 236.1 MB` (236.9 MB on the 39.49 s two-piece clip).
- Time-series example (F16, 34.8 s clip, `results/runs/vulkan_verbatim_F16_Recording_...csv`): worker
  dedicated 902.7 MiB right after load → 1154.1 MiB during compute → 928.1 MiB → exit; worker shared
  81.1 MiB → 84.5 MiB (never rises with scratch).
- **Both models are far below the <2 GB gate**; Q8_0's worst case (34.8 s) is 758 MiB. 39.49 s clip
  (2 pieces, largest 34.8 s) uses the same 236.9 MB scratch.
- Host RAM: Vulkan workers work in ~187–191 MiB RSS (plus driver/native overhead); private commit bytes
  1.0–1.7 GB (measured; includes mapped GGUF and host staging; not broken down further).

## 4. Accuracy — normalized WER, parity, formatting

**Normalizer** (`normalize_en` in `bench/analyze_baseline.py`): lowercase; `₹45,000` → `45000 rupees`
(currency symbol moved after the number), bare `₹` → `rupees`; `%` → `percent`; `&` → `and`; commas inside
digits removed; hyphens/slashes/sentence punctuation → spaces; whitespace collapsed. Digits are **not**
expanded to words (`P95`, `16.2`, `38.5`, `504` stay digits). WER via `jiwer.process_words`.
This treats "₹45,000" ≡ "45,000 rupees" and "38.5 percent" ≡ "38.5%" as matches.

| Config | Recording_2 | Recording_3 | Recording_4 | Recording | Macro WER | Micro WER (S/D/I/N) |
|---|---:|---:|---:|---:|---:|---|
| Vulkan F16 (verbatim) | 0.0000 | 0.1250 | 0.1087 | 0.1176 | 0.0878 | 0.1103 (11/2/3/145) |
| Vulkan Q8_0 (verbatim) | 0.0000 | 0.1250 | 0.1087 | 0.1176 | 0.0878 | 0.1103 |
| CPU Q8_0 (verbatim) | 0.0000 | 0.1250 | 0.1087 | 0.1176 | 0.0878 | 0.1103 |
| CPU F16 (verbatim) | 0.0000 | 0.1250 | 0.1087 | 0.1176 | 0.0878 | 0.1103 |
| Vulkan clean (F16/Q8_0) | 0.0000 | 0.1250 | 0.1087 | 0.1176 | 0.0878 | — |

**Greedy parity**: all 14 timed runs (+ cold runs) per clip, both fresh-process repeats, F16 Vulkan,
Q8_0 Vulkan, CPU Q8_0 and CPU F16 produce **byte-identical text** on all 4 clips (16/16 cells).
Upstream PyTorch reference parity is **UNVERIFIED** — needs the 912 MB `model.safetensors` download
(>300 MB approval gate); `torch 2.16.0` does have a cp314 win_amd64 wheel (126 MB) and `transformers`
5.27.1 exists, so Python 3.14 is not the blocker.

### F16 output vs ground truth (Q8_0/CPU identical; full texts in gitignored `results/baseline_raw.json`)

Only the decisive fragments are quoted here (full transcripts are not committed):

- **Recording_2 (0 errors)**: exact match, 7/7 words.
- **Recording_3 (WER 0.125, 3 errors)**: filler retained verbatim as `"Um,"`; `Polars` → `"Polar"` (plus
  insertion `the`). Correct: `"two lakh rows"`, `"Mumbai"`, `"Priya"`, punctuation.
- **Recording_4 (WER 0.1087, 5 errors)**: `"timeout of the Nginx reload"` (GT *after*), `"keyway"` (GT
  *QA*), `"runs through 504"` (GT *threw*), `"cut the version 2.4.1 release"` (GT *cut the v2.4.1
  release* → insertion `version` + `v2→2`). Correct: `JWT`, `Nginx`, `504`, `SQLite`, `S3`, `Friday`.
- **Recording (WER 0.1176, 8 errors)**: `"Bangalore"` (GT *Bengaluru*), `"Fast API"` (GT *FastAPI*, 2
  errors), `"async PGFS"` (GT *asyncpg upserts*, 2), `"config v2.yaml"` (GT *config v2 dot yaml*, missing
  `dot`), `"pull request from 42"` (GT *pull request 142*, 2). Semantically correct (normalized match):
  `psycopg2` (case only), `38.5%` = "38.5 percent", `"45,000 rupees"` = `₹45,000`, `1.4 GB`, `P95`,
  `9:30 am`, `Rohan`, `Kubernetes`, `PostgreSQL 16.2`.

### Formatting / `clean` vs `verbatim` diffs

- `clean` changes text only on **Recording_3**: removes `"Um,"` → `"Basically, check if Polar CSV…"`.
  Same normalized WER (0.125) because the ground truth contains the filler "Umm".
- Punctuation/casing as emitted: `38.5%` (verbatim GT: "38.5 percent"), `45,000 rupees` (GT `₹45,000`),
  `PSYCOPG2` uppercase, `config v2.yaml` (GT "config v2 dot yaml"), `9:30 am` lowercase, `Quick catch.`
  period vs GT colon, `double check` without hyphen. `clean` does not alter casing/punctuation conventions
  beyond dropping fillers/repetitions.
- Warm latency of `clean` vs `verbatim` is within noise (e.g. Q8_0 Recording 469 vs 463 ms).

## 5. Word timestamps cost (Vulkan, `timestamps="word"` vs `"none"`)

| Model | Clip | none ms | word ms | Δ ms | Δ % | encode ms (none→word) | decode ms (none→word) | words | text same | peak VRAM MiB |
|---|---|---:|---:|---:|---:|---|---|---:|---|---:|
| F16 | Recording_2 | 104.2 | 113.5 | +9.3 | +8.9% | 52.9→57.7 | 44.7→47.6 | 7 | yes | 945.8 |
| F16 | Recording_3 | 185.3 | 195.8 | +10.5 | +5.7% | 68.4→74.4 | 105.2→104.1 | 22 | yes | 976.9 |
| F16 | Recording_4 | 309.6 | 330.5 | +20.9 | +6.8% | 106.5→118.3 | 185.0→187.8 | 45 | yes | 1048.5 |
| F16 | Recording | 516.4 | 569.5 | +53.1 | +10.3% | 157.4→185.4 | 329.9→345.9 | 62 | yes | 1155.9 |
| Q8_0 | Recording_2 | 98.3 | 104.3 | +6.0 | +6.1% | 55.9→59.4 | 36.3→36.6 | 7 | yes | 549.0 |
| Q8_0 | Recording_3 | 161.1 | 171.9 | +10.8 | +6.7% | 71.8→77.7 | 80.4→80.8 | 22 | yes | 580.4 |
| Q8_0 | Recording_4 | 268.7 | 292.7 | +24.0 | +8.9% | 107.6→121.8 | 144.8→149.5 | 45 | yes | 652.2 |
| Q8_0 | Recording | 463.2 | 501.9 | +38.7 | +8.4% | 172.8→193.9 | 264.1→272.9 | 62 | yes | 760.1 |

Word timestamps are **not free** (+6–10% wall, +0–1.8 MiB peak VRAM) → leave `timestamps="none"` for
dictation. Both heads are 51.3 MiB F32 inside the loaded model even when `none` (see model breakdown), so
a custom engine that omits them saves that VRAM/file size separately. The binding reports `n_tokens=0`
even with `timestamps="word"` (it does populate `words`, e.g. 7/22/45/62), so token counts in analysis
come from tokenizing the output text with the model tokenizer (16/39/72/125 tokens).

## 6. Failure-mode tests (Vulkan, `Vulkan0`)

Fixtures made by `bench/make_fixtures.py` inside `recordings/wav16k/`. Raw JSON: `results/fail/*.json`
(also embedded in `results/baseline_raw.json → failure_modes`).

| Test | Model / mode | Result |
|---|---|---|
| **5 s digital silence** (`TEST_silence_5s.wav`, all zero samples) | F16, en, verbatim | **Hallucinated loop**: `"And then we have the, the, the, the, the, the, the, the, the, the."` No error raised; warm 124.3 ms (mel 2.8, encode 55.3, decode 63.1); vs 98–104 ms on real speech → **+20–26 ms decode waste**. Same text in cold & warm runs. |
| Silence | F16, en, clean | `"And then we have the second one, which is the second one."` (clean rewrites the loop, still hallucinated). |
| Silence | Q8_0, en, verbatim | Same text as F16 verbatim; warm 120.7 ms. |
| **5 s low-level noise** (`TEST_noise_5s.wav`, Gaussian σ=0.003 ≈ −50 dBFS RMS) | F16 & Q8_0, en, verbatim | **Empty text** (`""`), no hallucination; warm 68.3 ms (F16; encode 53.3, decode 8.5) / 71.2 ms (Q8_0). |
| **Short clip <3 s** (`TEST_short_2_4s.wav`, first 2.4 s of Recording_2 = "Run the Docker build") | F16, `language="en"` | `"Run the Docker build."` warm 60.0 ms (mel 1.5, encode 31.7, decode 24.6); cold first 340 ms. |
| Short clip | F16, **`language=None` (auto)** | Same text `"Run the Docker build."`; warm 61.0 ms. No degradation on this single clip (upstream reports +2.29 pp average on <3 s Common Voice; not reproduced here). |
| Recording_2 (4.67 s) with auto language | F16, `language=None` | Same text as explicit `en`. |
| **Long clip >35 s** (`TEST_long_39_5s.wav` = Recording.wav + Recording_2.wav = 39.488 s) | F16, en, verbatim | Runtime log: `long form: 631808 samples -> 2 piece(s): [0, 556800) [556800, 631808)`; `sched buffer Vulkan0 -> 236.9 MB`. Warm 618.5–623.3 ms (mel 16.1–16.7, encode 211.9–212.7, **decode 379.0–384.9**); joined text contains the full first transcript + `Run the Docker build with Vulkan enabled.`; no `OUTPUT_TRUNCATED`. |
| Long clip | Q8_0, en, verbatim | 2 pieces; warm 555.9–562.0 ms (mel 16.9–17.9, encode 229.2–229.3, decode 300.4–307.0). |

Notes:
- Neither silence nor noise hit the 512-token truncation cap in these 5 s fixtures; the silence output
  ended naturally at a period. A longer silence/loop could still hit `OUTPUT_TRUNCATED` (no repetition
  stop in upstream) — not observed here.
- All timings above are 2 timed runs after 1 warmup in a fresh process; "cold first" column in raw JSON.
- VRAM for fixture runs was not sampled externally; sched buffer log shows 31.7 MB for 5 s clips and
  236.9 MB for the 39.49 s clip (same as 34.8 s single-piece).

## 7. UNVERIFIED in this phase

- Upstream PyTorch (`transformers`) reference on one fixture — 912 MB `model.safetensors` download needs
  approval.
- External accuracy subsets: `ai4bharat/Svarah` and `VoiceArena/MonsoonASR-Open-ASR-leaderboard-en-IN`
  — dataset download/size approval + possible gating; not attempted.
- Q4_K_M, paysan q8enc-q4dec, OutlierSafe/BF16 variants, English draft head — all downloads >300 MB or
  need a fork source build; not tested. BF16 not natively supported by the Vulkan device.
- GPU clocks / clock ramp during warm-up and VAD-gated runs — no clock tool available.
- Silero VAD accuracy/latency — VAD model file not downloaded.
