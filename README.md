# STITCH: stages 2 and 3

Hair strands that are connected to the scalp, reconstructed from multi-view images.

This repository holds stages 2 and 3 of the hair reconstruction pipeline in
[STITCH: Structure Tensor Informed Topologically Coherent Hair Reconstruction](https://doi.org/10.1111/cgf.70640)
(Computer Graphics Forum):

2. **Hair volume and structure-tensor field.** The hair surfels of stage 1 are selected,
   the hair volume is carved from the hair masks and the head, and a field of structure
   tensors is initialised in it and optimised so that strands traced from the scalp follow
   the reconstructed hair.
3. **Strands.** Strands are traced through the optimised field and connected to the scalp.

The earlier stages are separate repositories, included as git submodules in `submodules/`:

| Stage | Repository |
|---|---|
| 0: hair orientation and line-based multi-view stereo (LPMVS) | [SMHC-Unofficial-Pytorch](https://github.com/Allrez/SMHC-Unofficial-Pytorch) |
| 1: 2D Gaussian surfels fitted to the images, masks and stage 0 | [Strand-Surfels](https://github.com/Allrez/Strand-Surfels) |
| head fit: FLAME head mesh, scalp and head depth maps | [ava-flame-fitting](https://github.com/Allrez/ava-flame-fitting) (not part of this repository) |

## Installation

Requirements: Linux, an NVIDIA GPU with a driver for CUDA 12.4 or later, and
[conda](https://docs.conda.io). The conda environment provides PyTorch 2.4.1 and the CUDA
12.4 toolkit that compiles the CUDA extensions of all three repositories. It covers
stages 0 to 3.

```bash
# 1. clone with the submodules (stage 0 has submodules of its own)
git clone --recursive https://github.com/vc-bonn/stitch.git
cd stitch

# 2. create and activate the environment
conda env create -f environment.yml
conda activate stitch

# 3. fused-ssim (stage 1; a CUDA extension, compiled against the installed PyTorch)
pip install --no-build-isolation \
    "git+https://github.com/rahul-goel/fused-ssim@a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38"

# 4. stage 0, stage 1 and this repository (all compile CUDA extensions)
pip install --no-build-isolation -e submodules/SMHC-Unofficial-Pytorch
pip install --no-build-isolation -e submodules/Strand-Surfels
pip install --no-build-isolation -e .
```

`--no-build-isolation` is required so that the extensions are built against the PyTorch
of the environment.

## Pipeline

### Inputs

```
data/<scene>/                       # dataset (layout of Strand-Surfels)
├── calibration.json                # per camera: OpenCV intrinsics and world-to-camera extrinsics
├── image/img_XXXXXX.png            # input images
├── hair/img_XXXXXX.png             # hair masks
└── body/img_XXXXXX.png             # optional foreground masks
```

SMHC-Unofficial-Pytorch has a Blender script that renders synthetic datasets and a script
that converts one frame of an [Ava-256](https://github.com/facebookresearch/ava-256)
capture (`datasets/real_world_data/transfer_ava_dataset.py`) to match the above format.

From the head fit (outputs of [ava-flame-fitting](https://github.com/Allrez/ava-flame-fitting)):

- the fitted FLAME head mesh (`.obj` or `.ply`);
- its depth map in every camera (`depth_XXXXXX.npy`);
- the scalp region of FLAME (`flame_scalp_vertex_indices.npy`, `flame_scalp_faces.npy`):
  generate them first with the `flame-scalp` command of the head-fit repository, which
  writes them into its `assets` folder (it needs the FLAME model and masks);
- real captures with a head scan: the depth maps of the scan, which carve the hair volume
  together with the fitted head.

### Running all stages

`scripts/run_pipeline.sh` runs stages 0 to 3 on one scene. Its settings are environment
variables (all of them are described at the top of the script), e.g. for the two scenes
of the paper:

```bash
# synthetic: the "Jewfro" model of CT2Hair
DATASET=data/jewfro OUTPUT=output/jewfro SCENE=jewfro \
HEAD_MESH=<head fit>/mesh_final.obj HEAD_DEPTH=<head fit>/depth \
SCALP_DIR=<head fit repository>/assets scripts/run_pipeline.sh

# real capture 20230816--1219--EPP420 of Ava-256
DATASET=data/epp420 OUTPUT=output/epp420 SCENE=epp420_ava256 REAL=1 \
HEAD_MESH=<head fit>/flame_fine_fitted.ply HEAD_DEPTH=<head fit>/depth \
SCAN_DEPTH=<head fit>/rec_depth SCALP_DIR=<head fit repository>/assets scripts/run_pipeline.sh
```

`SCENE` adds the settings of one of the paper's scenes (`configs/scenes/<SCENE>.yaml`) to
stages 2 and 3, `REAL=1` runs stages 0 and 1 with the settings of the paper's real capture, and
`FROM=2` starts at stage 2 with an existing stage-1 result
(`$OUTPUT/surfels/point_cloud/iteration_<i>/point_cloud.ply`, `STAGE1_RUN` sets another
folder than `surfels`).

### Stages 2 and 3

```bash
stitch-field --config configs/stitch.yaml --config configs/scenes/jewfro.yaml \
    --data.dataset data/jewfro \
    --data.stage1_ply output/jewfro/surfels/point_cloud/iteration_15000/point_cloud.ply \
    --head.mesh <head fit>/mesh_final.obj --head.depth_dir <head fit>/depth \
    --head.scalp_dir <head fit repository>/assets --name paper
stitch-trace --run output/jewfro/surfels/stitch/paper
```

`stitch-field` runs stage 2 in four steps: 2a selects the hair surfels of stage 1 (on the
visible surface and on the hair masks, at most 4 mm long), 2b carves the hair volume, 2c
initialises the field from the hair surfels and from strands grown from the scalp, and 2d
optimises it in four rounds. `--from volume` or `--from field` restarts from a later step
and reuses the earlier outputs. `stitch-trace` reads the run's settings and writes the
strands. The results go into the stage-1 run folder:

```
<stage-1 run>/stitch/<name>/
├── config.yaml                 settings of stitch-field
├── field/
│   ├── hair_surfels.ply        2a: the hair surfels (stage-1 format)
│   ├── volume.npz              2b: the hair volume
│   ├── field.npz               2c, 2d: the optimised field
│   ├── stats.json              counts, statistics of the rounds, times
│   └── events.out.tfevents.*   TensorBoard logs of the optimisation
└── strands/
    ├── config.yaml             settings of stitch-trace
    ├── strands.npy             [S, 100, 3] float32, root to tip, in metres
    └── stats.json
```

### Settings

[configs/stitch.yaml](configs/stitch.yaml) holds every setting of stages 2 and 3 with
its explanation, and its values are the defaults of the method. The settings of the
paper's two scenes are in `configs/scenes/` and go on top of it:

| File | Scene |
|---|---|
| [configs/scenes/jewfro.yaml](configs/scenes/jewfro.yaml) | "Jewfro" hair model of [CT2Hair](https://github.com/facebookresearch/CT2Hair), 136 synthetic views at 2048 × 2048 |
| [configs/scenes/epp420_ava256.yaml](configs/scenes/epp420_ava256.yaml) | capture `20230816--1219--EPP420` of [Ava-256](https://github.com/facebookresearch/ava-256), 80 views at 2048 × 1334 |

Later files override earlier ones, and every setting can be overridden on the command line
by its dotted name, e.g. `--field.iterations 500` or `--tracing.steps 500`. Unknown settings
are an error. The paths (`data.*`, `head.*`) are given on the command line.

Two options are later additions, not part of the published method, and are off by default:

- `surface.criterion: labels` selects the hair surfels by the hair labels of stage 1
  (also a later addition there) instead of the votes of the hair masks;
- `surface.long_max_anisotropy` keeps surfels longer than the 4 mm limit if they are thin
  (e.g. 0.05 for straight hair).

### Viewer

All stages can be watched in a [Polyscope](https://polyscope.run) viewer:
`--viewer.enabled true` during `stitch-field` and `stitch-trace` (the head and scalp, the
hair surfels, the hair volume, the field with the strands it supervises during the
optimisation, and the final strands), and
`stitch-view <run folder>` for a finished run. `debug: true` checks the CUDA operations
after every kernel (which would make things a bit slow!).

## Timing and memory

The two scenes of the paper with the settings of `configs/scenes/`, run one after the other
on an otherwise idle machine: NVIDIA RTX 3090 (24 GB), AMD Ryzen 9 5950X (16 cores),
PyTorch 2.4.1, CUDA 12.4. Times are wall-clock times of `stitch-field` and `stitch-trace`,
including loading the data.

| | jewfro | EPP420 (Ava-256) |
|---|---|---|
| views | 136 at 2048 × 2048 | 80 at 2048 × 1334 |
| stage-1 surfels → hair surfels (2a) | 374 k → 173 k | 492 k → 116 k |
| fine cells of the hair volume (2b) | 39.5 M | 26.8 M |
| stage 2 | 2 h 13 min | 2 h 5 min |
| 2a / 2b / 2c / 2d | 2 s / 1 min 46 s / 24 s / 2 h 11 min | 1 s / 45 s / 22 s / 2 h 4 min |
| stage 3 (field, tracing, post-processing) | 1 min 46 s (6 s, 83 s, 12 s) | 1 min 5 s (3 s, 47 s, 10 s) |
| strands | 148 755 | 118 180 |
| peak RAM, stage 2 / 3 | 9.0 / 4.5 GiB | 6.7 / 3.4 GiB |
| peak GPU memory, stage 2 / 3 | 12.0 / 10.5 GiB | 13.0 / 7.4 GiB |
| run folder on disk | 336 MB | 245 MB |

GPU memory is the device memory in use above the idle GPU (`nvidia-smi`, sampled every
2 s). A second run of each scene took the same time within 2 %.

## Citation

If you use STITCH in your research, please cite:

```bibtex
@article{https://doi.org/10.1111/cgf.70640,
  author  = {Vafaei, Alireza and Spindler, Jan and Dröge, Hannah and Plack, Markus and Stotko, Patrick and Klein, Reinhard},
  title   = {STITCH: Structure Tensor Informed Topologically Coherent Hair Reconstruction},
  journal = {Computer Graphics Forum},
  doi     = {10.1111/cgf.70640}
}
```

## License

STITCH is released under the [MIT License](LICENSE). The dependencies, the head fit and
the datasets the settings refer to are listed with their licenses in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
