# Third-party notices

STITCH (stages 2 and 3) is released under the MIT License (see `LICENSE`). The
repository contains no third-party code: the Python package and its C++/CUDA
extension (`stitch/csrc/`) are original code. This document lists the projects
STITCH builds on and the data the configurations refer to, together with their
licenses.

## Submodules (separate repositories)

| Project | License | Purpose |
|---|---|---|
| [SMHC-Unofficial-Pytorch](https://github.com/Allrez/SMHC-Unofficial-Pytorch) (`submodules/SMHC-Unofficial-Pytorch`) | MIT; includes [cudaKDTree](https://github.com/ingowald/cudaKDTree) (Apache-2.0) and [Eigen](https://eigen.tuxfamily.org) (MPL-2.0) as its own submodules | stage 0: hair orientation, line-based multi-view stereo |
| [Strand-Surfels](https://github.com/Allrez/Strand-Surfels) (`submodules/Strand-Surfels`) | MIT; third-party code listed in its own `THIRD_PARTY_NOTICES.md` | stage 1: 2D Gaussian surfels |

## Runtime dependencies of stages 2 and 3 (not included, installed separately)

| Project | License | Purpose |
|---|---|---|
| [PyTorch](https://github.com/pytorch/pytorch) | BSD-3-Clause | tensors, autograd, CUDA extensions |
| [Kaolin](https://github.com/NVIDIAGameWorks/kaolin) | Apache-2.0 | sparse octrees (structured point clouds), point-to-mesh distances |
| [Large Steps in Inverse Rendering](https://github.com/rgl-epfl/large-steps-pytorch) (`largesteps`) | BSD-3-Clause | `AdamUniform` optimizer of the field |
| [trimesh](https://github.com/mikedh/trimesh) | MIT | head mesh loading |
| [NumPy](https://github.com/numpy/numpy) / [SciPy](https://github.com/scipy/scipy) | BSD-3-Clause | numerics, rotations |
| [Polyscope](https://github.com/nmwsharp/polyscope) | MIT | interactive viewer |
| [Pillow](https://github.com/python-pillow/Pillow) | HPND | image I/O |
| [PyYAML](https://github.com/yaml/pyyaml) | MIT | configuration files |
| [tqdm](https://github.com/tqdm/tqdm) | MPL-2.0 / MIT | progress bars |
| [jaxtyping](https://github.com/patrick-kidger/jaxtyping) | MIT | tensor shape annotations |
| [TensorBoard](https://github.com/tensorflow/tensorboard) | Apache-2.0 | optimisation logs |

The dependencies of stages 0 and 1 are listed in their repositories.

## Head fit (not included)

STITCH reads the outputs of a FLAME head fit: the fitted head mesh, its depth maps,
and the scalp region (`flame_scalp_vertex_indices.npy`, `flame_scalp_faces.npy`),
which is derived from the [FLAME](https://flame.is.tue.mpg.de) head model. These
files are not part of this repository; they are produced with the head-fit repository
[ava-flame-fitting](https://github.com/Allrez/ava-flame-fitting) (MIT License) from
the FLAME model and masks, which are under the
[FLAME model license](https://flame.is.tue.mpg.de/modellicense.html) (non-commercial
scientific research, registration required) and are downloaded separately.

## Data (not included)

The scene settings in `configs/scenes/` are the settings for two scenes of the paper.
Only the settings are included here, no data or images.

| Dataset | License | Used by |
|---|---|---|
| [CT2Hair](https://github.com/facebookresearch/CT2Hair) (Shen et al., *CT2Hair: High-Fidelity 3D Hair Modeling using Computed Tomography*, ACM Transactions on Graphics 2023): the "Jewfro" hair model, rendered in 136 views | CC BY-NC 4.0 | `configs/scenes/jewfro.yaml` |
| [Ava-256](https://github.com/facebookresearch/ava-256) (Martinez et al., *Codec Avatar Studio: Paired Human Captures for Complete, Driveable, and Generalizable Avatars*, NeurIPS 2024): capture `20230816--1219--EPP420` | CC BY-NC 4.0 | `configs/scenes/epp420_ava256.yaml` |
