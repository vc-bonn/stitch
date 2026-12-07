#!/bin/bash
# The whole pipeline on one scene: stage 0 (SMHC / LPMVS), stage 1 (Strand-Surfels),
# stage 2 (stitch-field) and stage 3 (stitch-trace).
#
# Usage (settings as environment variables), e.g. the two scenes of the paper:
#
#   DATASET=data/jewfro OUTPUT=output/jewfro SCENE=jewfro \
#   HEAD_MESH=<head fit>/mesh_final.obj HEAD_DEPTH=<head fit>/depth \
#   SCALP_DIR=<head fit repository>/assets scripts/run_pipeline.sh
#
#   DATASET=data/epp420 OUTPUT=output/epp420 SCENE=epp420_ava256 REAL=1 \
#   HEAD_MESH=<head fit>/flame_fine_fitted.ply HEAD_DEPTH=<head fit>/depth \
#   SCAN_DEPTH=<head fit>/rec_depth SCALP_DIR=<head fit repository>/assets scripts/run_pipeline.sh
#
# Required:
#   DATASET     dataset folder: image/, hair/, calibration.json (body/ optional)
#   OUTPUT      output folder of the scene (stage 0 writes int/ and filtered/ here)
#   HEAD_MESH   fitted head mesh of the head fit (FLAME topology)
#   HEAD_DEPTH  folder of the head mesh's depth maps (depth_XXXXXX.npy)
#   SCALP_DIR   folder with flame_scalp_vertex_indices.npy and flame_scalp_faces.npy
# Optional:
#   SCENE       settings of a scene of the paper for stages 2 and 3: configs/scenes/<SCENE>.yaml
#               on top of configs/stitch.yaml (jewfro, epp420_ava256; default: none)
#   REAL=1      stages 0 and 1 with the settings of the paper's real capture (SMHC view
#               angle and depth range, 30 000 stage-1 iterations)
#   SCAN_DEPTH  real captures: folder of the head scan's depth maps
#   STAGE1_RUN  name of the stage-1 run (default: surfels)
#   NAME        name of the STITCH run (default: default)
#   FROM        first stage to run, 0-3 (default: 0)
#   GPU         CUDA device (default: 0)
#   SMHC_DIR    stage-0 repository (default: submodules/SMHC-Unofficial-Pytorch)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${DATASET:?set DATASET}" "${OUTPUT:?set OUTPUT}" "${HEAD_MESH:?set HEAD_MESH}"
: "${HEAD_DEPTH:?set HEAD_DEPTH}" "${SCALP_DIR:?set SCALP_DIR}"
REAL="${REAL:-0}"
SCENE="${SCENE:-}"
SCAN_DEPTH="${SCAN_DEPTH:-}"
STAGE1_RUN="${STAGE1_RUN:-surfels}"
NAME="${NAME:-default}"
FROM="${FROM:-0}"
PYTHON="${PYTHON:-python}"
SMHC_DIR="${SMHC_DIR:-$REPO/submodules/SMHC-Unofficial-Pytorch}"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"

DATASET="$(realpath "$DATASET")"
OUTPUT="$(realpath -m "$OUTPUT")"
mkdir -p "$OUTPUT"

if [ "$REAL" = 1 ]; then
    ITERATION=30000
    STAGE0_ARGS=(--neighboring_views_maximum_angle_diff 35 --lpmvs_maximum_depth 1.9
                 --lpmvs_minimum_depth 0.1)
    STAGE1_ARGS=(--optimization.iterations 30000 --optimization.densify_until_iter 15000
                 --optimization.position_lr_max_steps 30000
                 --optimization.test_iterations 7000 15000 30000
                 --optimization.save_iterations 7000 15000 30000
                 --optimization.checkpoint_iterations 7000 15000 30000)
else
    ITERATION=15000
    STAGE0_ARGS=()
    STAGE1_ARGS=()
fi
CONFIGS=(--config "$REPO/configs/stitch.yaml")
if [ -n "$SCENE" ]; then
    SCENE_CONFIG="$REPO/configs/scenes/$SCENE.yaml"
    [ -f "$SCENE_CONFIG" ] || { echo "no scene settings $SCENE_CONFIG" >&2; exit 1; }
    CONFIGS+=(--config "$SCENE_CONFIG")
fi
STAGE1_DIR="$OUTPUT/$STAGE1_RUN"
STAGE1_PLY="$STAGE1_DIR/point_cloud/iteration_$ITERATION/point_cloud.ply"
RUN_DIR="$STAGE1_DIR/stitch/$NAME"

if [ "$FROM" -le 0 ]; then
    echo "== stage 0: line-based multi-view stereo (SMHC)"
    (cd "$SMHC_DIR" && "$PYTHON" main.py --dataset_path "$DATASET" --output_path "$OUTPUT" \
        "${STAGE0_ARGS[@]}" --no_fusion --no_strand_segment_generation --no_multiview_hair_growing)
fi

if [ "$FROM" -le 1 ]; then
    echo "== stage 1: strand surfels"
    strand-surfels-train --data "$DATASET" --smhc "$OUTPUT" --run "$STAGE1_DIR" --viewer off \
        "${STAGE1_ARGS[@]}"
fi

if [ "$FROM" -le 2 ]; then
    echo "== stage 2: hair volume and structure-tensor field"
    SCAN_ARGS=()
    if [ -n "$SCAN_DEPTH" ]; then SCAN_ARGS=(--head.scan_depth_dir "$(realpath "$SCAN_DEPTH")"); fi
    stitch-field "${CONFIGS[@]}" --run "$RUN_DIR" \
        --data.dataset "$DATASET" --data.stage1_ply "$STAGE1_PLY" \
        --head.mesh "$(realpath "$HEAD_MESH")" --head.depth_dir "$(realpath "$HEAD_DEPTH")" \
        --head.scalp_dir "$(realpath "$SCALP_DIR")" "${SCAN_ARGS[@]}"
fi

echo "== stage 3: strands"
stitch-trace --run "$RUN_DIR"
echo "strands: $RUN_DIR/strands/strands.npy"
