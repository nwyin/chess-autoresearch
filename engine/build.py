"""Build the C99 8x8 FIDE Chess shared library."""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parent


def lib_path() -> Path:
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    return ENGINE_DIR / f"libchess{ext}"


def build() -> Path:
    src = ENGINE_DIR / "chess.c"
    out = lib_path()
    cmd = [
        "cc",
        "-O3",
        "-march=native",
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-pthread",
        "-shared",
        "-fPIC",
        str(src),
        "-o",
        str(out),
    ]
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)
    assert out.exists(), f"Missing built library at {out}"
    return out


if __name__ == "__main__":
    built = build()
    print(f"Built {built}")
    sys.exit(0)
