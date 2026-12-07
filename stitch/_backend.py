"""Loader of the compiled extension ``stitch._C``.

The extension is normally compiled when the package is installed
(``pip install --no-build-isolation -e .``, see ``setup.py``). If the compiled
module is not available, it is built just-in-time with
:func:`torch.utils.cpp_extension.load` and cached in the PyTorch extension
directory (``~/.cache/torch_extensions`` by default), so only the first import
is slow.
"""

from __future__ import annotations

import glob
import os
from types import ModuleType

import torch  # noqa: F401  # pylint: disable=unused-import  # loads libtorch for the extension

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
CSRC_DIR = os.path.join(_PACKAGE_DIR, "csrc")

# compiler flags shared by setup.py and the JIT build; the tracing and the
# direction disambiguation run on the CPU with OpenMP
# -fno-wrapv undoes Python's default -fwrapv, which makes the OpenMP loops ~15 % slower.
CXX_FLAGS = ["-O3", "-std=c++17", "-fopenmp", "-fno-wrapv"]
NVCC_FLAGS = ["-O3", "-std=c++17", "-Xcompiler", "-fopenmp"]
LINK_FLAGS = ["-lgomp"]


def source_files() -> list[str]:
    """All C++/CUDA sources of the extension."""
    return sorted(
        glob.glob(os.path.join(CSRC_DIR, "*.cpp")) + glob.glob(os.path.join(CSRC_DIR, "*.cu"))
    )


def _load() -> ModuleType:
    try:
        # pylint: disable-next=import-outside-toplevel,no-name-in-module
        from stitch import _C  # type: ignore[attr-defined]

        return _C
    except ImportError:
        pass

    from torch.utils.cpp_extension import load  # pylint: disable=import-outside-toplevel

    return load(
        name="stitch_ext",
        sources=source_files(),
        extra_include_paths=[CSRC_DIR],
        extra_cflags=CXX_FLAGS,
        extra_cuda_cflags=NVCC_FLAGS,
        extra_ldflags=LINK_FLAGS,
        verbose=bool(os.environ.get("STITCH_VERBOSE_BUILD")),
    )


_C = _load()
