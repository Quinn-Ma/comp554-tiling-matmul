#!/usr/bin/env python3
"""Builds native Windows binaries with the Zig C compiler (no Visual Studio or Windows SDK
needed): build/win/mm_scalar.exe, mm_vec.exe and mm_vec_nofma.exe.

    .venv/Scripts/python -m pip install ziglang
    .venv/Scripts/python scripts/build_native.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "win"
VARIANTS = {
    # Inner loops kept scalar, as in the gcc build.
    "mm_scalar": ["-O2", "-fno-vectorize", "-fno-slp-vectorize", "-DNOVEC"],
    "mm_vec": ["-O3", "-march=native"],
    # As mm_vec, without fused multiply-add.
    "mm_vec_nofma": ["-O3", "-march=native", "-ffp-contract=off"],
}

OUT.mkdir(parents=True, exist_ok=True)
for name, flags in VARIANTS.items():
    cmd = [sys.executable, "-m", "ziglang", "cc", "-target", "x86_64-windows-gnu", "-Wall",
           *flags, "-o", str(OUT / f"{name}.exe"), str(ROOT / "src" / "mm.c")]
    subprocess.run(cmd, check=True)
version = subprocess.run([sys.executable, "-m", "ziglang", "version"], capture_output=True,
                         text=True).stdout.strip()
print(f"Built {', '.join(VARIANTS)} in {OUT} with zig cc {version}")
