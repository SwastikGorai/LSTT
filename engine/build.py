# builds the custom engine: compiles every glsl compute shader to spir-v with glslc, then links
# engine/build/lstt_engine.exe with g++ (mingw) against the vulkan sdk import lib.
# what changed: m1 added this + the encoder; m2/m3 added decoder/tokenizer shaders and the m3 tuning
# shaders (quant_q8, gemm_q8a, dec_cross_partial/reduce, subgroup gemv/rmsnorm). needs vulkan sdk
# (glslc + headers + vulkan-1.lib) and mingw g++; no python packages needed at runtime.
"""Build the M1 custom encoder (shaders -> SPIR-V, main.cpp -> engine/build/lstt_engine.exe).

Requires the Vulkan SDK (glslc, headers, vulkan-1.lib; VULKAN_SDK or --sdk) and MinGW-w64 g++
(MSYS2; --cxx / CXX). Mirrors microbench/run_microbench.py.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "engine"
BUILD = ENGINE / "build"
SHADERS = BUILD / "shaders"
DEFAULT_SDK = Path(r"D:\VulkanSDK\1.4.370.0")
DEFAULT_CXX = Path(r"C:\msys64\mingw64\bin\g++.exe")


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdk", default=os.environ.get("VULKAN_SDK") or str(DEFAULT_SDK))
    ap.add_argument("--cxx", default=os.environ.get("CXX") or shutil.which("g++") or str(DEFAULT_CXX))
    ap.add_argument("--shaders-only", action="store_true")
    args = ap.parse_args()

    sdk = Path(args.sdk)
    glslc = sdk / "Bin" / "glslc.exe"
    if not glslc.exists():
        raise SystemExit(f"glslc not found under {sdk}")
    SHADERS.mkdir(parents=True, exist_ok=True)
    for comp in sorted((ENGINE / "shaders").glob("*.comp")):
        run(
            [
                str(glslc),
                "-O",
                "--target-env=vulkan1.3",
                "-fshader-stage=compute",
                "-o",
                str(SHADERS / (comp.stem + ".spv")),
                str(comp),
            ]
        )
    if args.shaders_only:
        return
    run(
        [
            args.cxx,
            "-O3",
            "-ffp-contract=off",
            "-std=c++20",
            "-static-libgcc",
            "-static-libstdc++",
            f"-I{sdk / 'Include'}",
            str(ENGINE / "src" / "main.cpp"),
            str(sdk / "Lib" / "vulkan-1.lib"),
            "-o",
            str(BUILD / "lstt_engine.exe"),
        ]
    )


if __name__ == "__main__":
    main()
