// SPDX-License-Identifier: MIT
//
// Trilinear interpolation of per-corner features from a coarse octree level to
// the corners of a finer level (CUDA). Coarse corners missing from the coarse
// grid contribute nothing (their weight is dropped, not renormalised).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>

#include "common.h"
#include "grid.h"
#include "ops.h"

namespace stitch {
namespace {

constexpr int kThreads = 256;
constexpr int kChannels = 6;

__global__ void coarse_to_fine_kernel(const uint64_t* fine_codes, int n_fine,
                                      const uint64_t* coarse_codes, int n_coarse,
                                      const float* coarse, int level_diff, float* fine) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_fine) return;

    const int3 idx = morton_decode(fine_codes[i]);
    const int3 base = make_int3(idx.x >> level_diff, idx.y >> level_diff, idx.z >> level_diff);
    const int scale = 1 << level_diff;
    const float inv_scale = 1.0f / (float)scale;
    // position inside the coarse cell, in [0, 1)
    const float u = (float)(idx.x & (scale - 1)) * inv_scale;
    const float v = (float)(idx.y & (scale - 1)) * inv_scale;
    const float w = (float)(idx.z & (scale - 1)) * inv_scale;

    float out[kChannels] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int dx = (k >> 0) & 1, dy = (k >> 1) & 1, dz = (k >> 2) & 1;
        const int j = find_code(morton_encode(base.x + dx, base.y + dy, base.z + dz),
                                coarse_codes, n_coarse);
        if (j != -1) {
            const float weight =
                (dx ? u : (1.0f - u)) * (dy ? v : (1.0f - v)) * (dz ? w : (1.0f - w));
#pragma unroll
            for (int f = 0; f < kChannels; ++f) out[f] += coarse[j * kChannels + f] * weight;
        }
    }
#pragma unroll
    for (int f = 0; f < kChannels; ++f) fine[i * kChannels + f] = out[f];
}

}  // namespace

torch::Tensor interpolate_coarse_to_fine(const torch::Tensor& fine_codes,
                                         const torch::Tensor& coarse_codes,
                                         const torch::Tensor& coarse_features, int64_t level_diff,
                                         bool debug) {
    for (const auto* t : {&fine_codes, &coarse_codes}) {
        STITCH_CHECK_CUDA(*t);
        STITCH_CHECK_DTYPE(*t, torch::kInt64);
    }
    STITCH_CHECK_CUDA(coarse_features);
    STITCH_CHECK_DTYPE(coarse_features, torch::kFloat32);
    TORCH_CHECK(coarse_features.dim() == 2 && coarse_features.size(0) == coarse_codes.numel() &&
                    coarse_features.size(1) == kChannels,
                "coarse_features must have shape [len(coarse_codes), 6]");
    TORCH_CHECK(level_diff >= 0 && level_diff < 21, "invalid level difference");
    TORCH_CHECK(fine_codes.numel() < INT32_MAX && coarse_codes.numel() < INT32_MAX,
                "too many corners");
    const c10::cuda::CUDAGuard guard(fine_codes.device());
    const torch::Tensor fc = fine_codes.contiguous();
    const torch::Tensor cc = coarse_codes.contiguous();
    const torch::Tensor cf = coarse_features.contiguous();
    const int n_fine = static_cast<int>(fc.numel());
    torch::Tensor fine = torch::zeros({n_fine, kChannels}, cf.options());
    if (n_fine == 0) return fine;
    coarse_to_fine_kernel<<<(n_fine + kThreads - 1) / kThreads, kThreads, 0,
                            at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint64_t*>(fc.data_ptr<int64_t>()), n_fine,
        reinterpret_cast<const uint64_t*>(cc.data_ptr<int64_t>()), static_cast<int>(cc.numel()),
        cf.data_ptr<float>(), static_cast<int>(level_diff), fine.data_ptr<float>());
    STITCH_KERNEL_CHECK(debug);
    return fine;
}

}  // namespace stitch
