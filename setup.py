"""Build script of the CUDA extension ``stitch._C``.

Package metadata lives in ``pyproject.toml``. Install with

    pip install --no-build-isolation -e .

Set ``STITCH_NO_EXTENSION=1`` to skip the compilation.
"""

import glob
import os

from setuptools import setup

ROOT = os.path.dirname(os.path.abspath(__file__))
CSRC = os.path.join("stitch", "csrc")
# The tracing and direction disambiguation run on the CPU with OpenMP
# (keep in sync with stitch/_backend.py).
# -fno-wrapv undoes Python's default -fwrapv, which makes the OpenMP loops ~15 % slower.
CXX_FLAGS = ["-O3", "-std=c++17", "-fopenmp", "-fno-wrapv"]
NVCC_FLAGS = ["-O3", "-std=c++17", "-Xcompiler", "-fopenmp"]
LINK_FLAGS = ["-lgomp"]


def extensions():
    """CUDA extension modules and the build command (empty when skipped)."""
    if os.environ.get("STITCH_NO_EXTENSION"):
        return [], {}
    from torch.utils.cpp_extension import (  # pylint: disable=import-outside-toplevel
        BuildExtension,
        CUDAExtension,
    )

    sources = sorted(glob.glob(os.path.join(CSRC, "*.cpp")) + glob.glob(os.path.join(CSRC, "*.cu")))
    ext = CUDAExtension(
        name="stitch._C",
        sources=sources,
        include_dirs=[os.path.join(ROOT, CSRC)],
        extra_compile_args={"cxx": CXX_FLAGS, "nvcc": NVCC_FLAGS},
        extra_link_args=LINK_FLAGS,
    )
    return [ext], {"build_ext": BuildExtension}


ext_modules, cmdclass = extensions()
setup(ext_modules=ext_modules, cmdclass=cmdclass)
