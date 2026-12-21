import platform
import sys
from setuptools import Extension, setup
from Cython.Build import cythonize

if sys.platform != "darwin" or platform.machine() != "arm64":
    raise RuntimeError(
        "Use native arm64 macOS Python on Apple Silicon, outside Rosetta."
    )
ext = Extension(
    "pyrust_ml._native",
    ["src/pyrust_ml/_native.pyx"],
    include_dirs=["src/pyrust_ml", "src/pyrust_ml/kernels"],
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
