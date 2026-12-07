// SPDX-License-Identifier: MIT
//
// Operations of the extension stitch._C. The Python wrappers with their
// documentation are in stitch/ops.py.

#pragma once

#include <torch/extension.h>

#include <tuple>

namespace stitch {

// surfels.cu (CUDA)
torch::Tensor surfel_cells(const torch::Tensor& means, const torch::Tensor& scales,
                           const torch::Tensor& quats, const torch::Tensor& opacities,
                           const torch::Tensor& min_corner, double cell_size, bool debug);

std::tuple<torch::Tensor, torch::Tensor> splat_surfels(
    const torch::Tensor& means, const torch::Tensor& scales, const torch::Tensor& quats,
    const torch::Tensor& opacities, const torch::Tensor& grid_center, double grid_scale,
    int64_t level, bool tight, const torch::Tensor& corner_codes, bool debug);

// interpolate.cu (CUDA)
torch::Tensor interpolate_coarse_to_fine(const torch::Tensor& fine_codes,
                                         const torch::Tensor& coarse_codes,
                                         const torch::Tensor& coarse_features, int64_t level_diff,
                                         bool debug);

// chirality.cpp (CPU, OpenMP)
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
resolve_directions(const torch::Tensor& corner_codes, const torch::Tensor& surface,
                   const torch::Tensor& s_grid, const torch::Tensor& strands,
                   const torch::Tensor& valid, const torch::Tensor& grid_center,
                   double grid_scale, int64_t level, int64_t segment_steps,
                   int64_t power_iterations, bool keep_segments, int64_t num_threads, bool debug);

torch::Tensor invalid_direction_strands(const torch::Tensor& field, const torch::Tensor& confidences,
                                        const torch::Tensor& corner_codes,
                                        const torch::Tensor& surface, const torch::Tensor& strands,
                                        const torch::Tensor& valid,
                                        const torch::Tensor& grid_center, double grid_scale,
                                        int64_t level, int64_t num_threads, bool debug);

// tracing.cpp (CPU, OpenMP)
std::tuple<torch::Tensor, torch::Tensor> trace_strands(
    const torch::Tensor& corner_codes, const torch::Tensor& corner_flags,
    const torch::Tensor& corner_normals, const torch::Tensor& s_grid,
    const torch::Tensor& surface_codes, const torch::Tensor& coarse_field,
    const torch::Tensor& coarse_confidences, const torch::Tensor& coarse_codes,
    const torch::Tensor& grid_center, double grid_scale, int64_t level, int64_t coarse_level,
    int64_t max_steps, double step_size, bool check_directions, int64_t power_iterations,
    int64_t num_threads, bool verbose, bool debug);

int64_t openmp_max_threads();

}  // namespace stitch
