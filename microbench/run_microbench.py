# one-shot runner for the microbench: compiles microbench/shaders/*.comp with glslc, builds main.cpp
# with g++ against the vulkan sdk, runs it and writes results/microbench_gfx1012.json.
# added in m0 to check what the rx 5500m (gfx1012) can actually do before writing the custom engine.
"""Build and run the gfx1012 Vulkan compute microbenchmarks (M0).

Requires: Vulkan SDK (glslc + headers + vulkan-1.lib; set VULKAN_SDK or pass --sdk) and a
C++20 MinGW-w64 g++ (MSYS2 mingw64; override with --cxx or CXX env).
Writes the raw results to results/microbench_gfx1012.json (gitignored).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MB = ROOT / "microbench"
BUILD = MB / "build"
SHADER_OUT = BUILD / "shaders"
DEFAULT_SDK = Path(r"D:\VulkanSDK\1.4.370.0")
DEFAULT_CXX = Path(r"C:\msys64\mingw64\bin\g++.exe")


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd))
    return subprocess.run(cmd, check=True, text=True, **kw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdk", default=os.environ.get("VULKAN_SDK") or str(DEFAULT_SDK))
    ap.add_argument("--cxx", default=os.environ.get("CXX") or shutil.which("g++") or str(DEFAULT_CXX))
    ap.add_argument("--device", default="", help="physical device name substring (default: RX 5500M)")
    ap.add_argument("--out", default=str(ROOT / "results" / "microbench_gfx1012.json"))
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()

    sdk = Path(args.sdk)
    glslc = sdk / "Bin" / "glslc.exe"
    if not glslc.exists():
        raise SystemExit(f"glslc not found under {sdk}; set VULKAN_SDK or pass --sdk")

    SHADER_OUT.mkdir(parents=True, exist_ok=True)
    if not args.skip_build:
        for comp in sorted((MB / "shaders").glob("*.comp")):
            spv = SHADER_OUT / (comp.stem + ".spv")
            run([str(glslc), "-O", "--target-env=vulkan1.3", "-fshader-stage=compute", "-o", str(spv), str(comp)])
        exe = BUILD / "microbench.exe"
        run(
            [
                args.cxx,
                "-O2",
                "-std=c++20",
                "-static-libgcc",
                "-static-libstdc++",
                f"-I{sdk / 'Include'}",
                str(MB / "main.cpp"),
                str(sdk / "Lib" / "vulkan-1.lib"),
                "-o",
                str(exe),
            ]
        )
    exe = BUILD / "microbench.exe"
    cmd = [str(exe), str(SHADER_OUT), args.out]
    if args.device:
        cmd += ["--device", args.device]
    run(cmd)

    data = json.loads(Path(args.out).read_text(encoding="utf-8"))
    bad = [r for r in data["results"] if not r["ok"]]
    print(f"\n{len(data['results'])} benchmarks, {len(bad)} failed checks -> {args.out}")
    for r in bad:
        print("  FAIL", r["kernel"], r["shape"], r["note"])


if __name__ == "__main__":
    main()
