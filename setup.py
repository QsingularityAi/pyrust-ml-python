import os
import platform
import sys

if sys.platform != "darwin" or platform.machine() != "arm64":
    raise RuntimeError(
        "Use native arm64 macOS Python on Apple Silicon, outside Rosetta."
    )
# Universal2 Python otherwise also compiles the NEON sources for Intel.
os.environ["ARCHFLAGS"] = "-arch arm64"
os.environ["_PYTHON_HOST_PLATFORM"] = "macosx-12.0-arm64"
os.environ["MACOSX_DEPLOYMENT_TARGET"] = "12.0"

from setuptools import Extension, setup
from Cython.Build import cythonize

# Use the bundled frontend in isolated builds, including from the sdist.
from pathlib import Path
from runpy import run_path

run_path("compiler/pyrust.py")["generate"](
    Path("compiler"), Path("build/generated/array_ops.h")
)

ext = Extension(
    "pyrust_ml._native",
    ["src/pyrust_ml/_native.pyx", "src/pyrust_ml/kernels/bridge.m"],
    extra_link_args=[
        "-mmacosx-version-min=12.0",
        "-framework",
        "Metal",
        "-framework",
        "Foundation",
    ],
    include_dirs=["build/generated", "src/pyrust_ml", "src/pyrust_ml/kernels"],
    extra_compile_args=[
        "-std=c11",
        "-O3",
        "-fblocks",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-fvisibility=hidden",
    ],
)
setup(ext_modules=cythonize([ext], build_dir="build/cython", language_level=3))
