// SPDX-License-Identifier: MIT
//
// Surfels on grids (CUDA).
//
// * surfel_cells: the cells of a regular grid in which a surfel's Gaussian
//   weight exceeds 0.01, as a list of integer cell indices (one entry per
//   surfel and cell, in surfel order).
// * splat_surfels: structure tensors on the corners of a sparse octree level,
//   the weighted mean of t tᵀ over the surfels near each corner (t = strand
//   direction, the surfel's first tangent axis).
//
// Both evaluate the surfel's 3D Gaussian with standard deviations
// (scale_0, scale_1, scale_1) along its axes (strand direction, second tangent,
// normal). The corner pass collects (corner, surfel) pairs, sorts them by
// corner code with a stable sort (so each corner sums its surfels in surfel
// order) and finds each corner's range in the sorted list by binary search.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cub/cub.cuh>

#include <cstdint>

#include "common.h"
#include "grid.h"
#include "ops.h"

namespace stitch {
namespace {

constexpr int kThreads = 256;

inline int blocks_for(int64_t n) { return static_cast<int>((n + kThreads - 1) / kThreads); }

// Columns of the rotation matrix of the quaternion q = (w, x, y, z), stored in
// q.x, q.y, q.z, q.w (normalised here): the surfel's strand direction, second
// tangent and normal.
__device__ inline void rotation_axes(const float4& q, float3& ax, float3& ay, float3& az) {
    const float inv = rsqrtf(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    const float w = q.x * inv;
    const float x = q.y * inv;
    const float y = q.z * inv;
    const float z = q.w * inv;
    ax = make_float3(1.f - 2.f * (y * y + z * z), 2.f * (x * y + w * z), 2.f * (x * z - w * y));
    ay = make_float3(2.f * (x * y - w * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z + w * x));
    az = make_float3(2.f * (x * z + w * y), 2.f * (y * z - w * x), 1.f - 2.f * (x * x + y * y));
}

// The kernels below evaluate each surfel's Gaussian at grid points. Keep the order
// of the statements: the compiler's contraction of multiply-adds depends on it, and
// with it the last bits of the results.

// surfel_cells, count pass (cells == nullptr: writes counts[i]) or write pass
// (cells at offsets[i]). A cell is touched if the weight at its centre exceeds 0.01.
__global__ void cells_kernel(int n, const float* __restrict__ means,
                             const float* __restrict__ scales, const float* __restrict__ quats,
                             const float* __restrict__ opacities,
                             const float* __restrict__ min_corner, float cell_size,
                             const int64_t* __restrict__ offsets,
                             int* __restrict__ counts, int* __restrict__ cells) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float3 p = make_float3(means[3 * i], means[3 * i + 1], means[3 * i + 2]);
    const float4 q = make_float4(quats[4 * i], quats[4 * i + 1], quats[4 * i + 2], quats[4 * i + 3]);
    const float2 s = make_float2(scales[2 * i], scales[2 * i + 1]);
    const float op = opacities[i];
    int64_t k = cells != nullptr ? offsets[i] : 0;
    const float3 m = make_float3(min_corner[0], min_corner[1], min_corner[2]);

    float3 tx, ty, tz;
    rotation_axes(q, tx, ty, tz);
    // search radius along the strand: 3 standard deviations, less for low opacity
    const float cutoff = sqrtf(max(9.f + 2 * logf(op), 1e-6f));
    const float r = s.x * cutoff;
    const float inv = 1.0f / cell_size;
    // float -> int conversion truncates towards zero
    const int3 lo = make_int3((p.x - r - m.x) * inv, (p.y - r - m.y) * inv, (p.z - r - m.z) * inv);
    const int3 hi = make_int3((p.x + r - m.x) * inv, (p.y + r - m.y) * inv, (p.z + r - m.z) * inv);

    int count = 0;
    for (int gz = lo.z; gz <= hi.z; ++gz) {
        for (int gy = lo.y; gy <= hi.y; ++gy) {
            for (int gx = lo.x; gx <= hi.x; ++gx) {
                const float3 c = make_float3((gx + 0.5f) * cell_size + m.x,
                                             (gy + 0.5f) * cell_size + m.y,
                                             (gz + 0.5f) * cell_size + m.z);
                const float3 d = make_float3(c.x - p.x, c.y - p.y, c.z - p.z);
                const float u = (1.f / s.x) * (tx.x * d.x + tx.y * d.y + tx.z * d.z);
                const float v = (1.f / s.y) * (ty.x * d.x + ty.y * d.y + ty.z * d.z);
                const float w = (1.f / s.y) * (tz.x * d.x + tz.y * d.y + tz.z * d.z);
                const float dist_sq = (u * u) + (v * v) + (w * w);
                const float weight = op * expf(-0.5f * dist_sq);
                if (weight > 0.01f) {
                    if (cells != nullptr) {
                        cells[3 * k] = gx;
                        cells[3 * k + 1] = gy;
                        cells[3 * k + 2] = gz;
                        ++k;
                    } else {
                        ++count;
                    }
                }
            }
        }
    }
    if (cells == nullptr) counts[i] = count;
}

struct CornerGrid {
    float3 center;
    float scale;
    int level;
};

// splat_surfels, count pass (codes == nullptr: writes counts[i]) or write pass
// ((corner code, surfel) pairs at offsets[i]). A corner is touched if the
// weight there, with standard deviations clamped to at least one cell, is at
// least 0.1. Corners are enumerated whether they are in the grid or not.
__global__ void corners_kernel(int n, const float* __restrict__ means,
                               const float* __restrict__ scales, const float* __restrict__ quats,
                               const float* __restrict__ opacities, CornerGrid grid,
                               const int64_t* __restrict__ offsets, int* __restrict__ counts,
                               uint64_t* __restrict__ codes, int* __restrict__ surfel_ids) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float3 p = make_float3(means[3 * i], means[3 * i + 1], means[3 * i + 2]);
    const float4 q = make_float4(quats[4 * i], quats[4 * i + 1], quats[4 * i + 2], quats[4 * i + 3]);
    const float2 s = make_float2(scales[2 * i], scales[2 * i + 1]);
    const float op = opacities[i];
    int64_t k = codes != nullptr ? offsets[i] : 0;
    const float3 c0 = grid.center;
    const int level = grid.level;
    const float scale = grid.scale;

    float3 tx, ty, tz;
    rotation_axes(q, tx, ty, tz);
    const float cutoff = sqrtf(max(9.f + 2 * logf(op), 1e-6f));
    const float r = s.x * cutoff;
    const int3 lo = make_int3(
        floorf(0.5f * exp2f(static_cast<float>(level)) * ((p.x - r - c0.x) / scale + 1.f)),
        floorf(0.5f * exp2f(static_cast<float>(level)) * ((p.y - r - c0.y) / scale + 1.f)),
        floorf(0.5f * exp2f(static_cast<float>(level)) * ((p.z - r - c0.z) / scale + 1.f)));
    const int3 hi = make_int3(
        ceilf(0.5f * exp2f(static_cast<float>(level)) * ((p.x + r - c0.x) / scale + 1.f)),
        ceilf(0.5f * exp2f(static_cast<float>(level)) * ((p.y + r - c0.y) / scale + 1.f)),
        ceilf(0.5f * exp2f(static_cast<float>(level)) * ((p.z + r - c0.z) / scale + 1.f)));
    const float cell = scale / exp2f(static_cast<float>(level - 1));
    const float2 inv_sigma = make_float2(1.f / fmaxf(s.x, cell), 1.f / fmaxf(s.y, cell));

    int count = 0;
    for (int gz = lo.z; gz <= hi.z; ++gz) {
        for (int gy = lo.y; gy <= hi.y; ++gy) {
            for (int gx = lo.x; gx <= hi.x; ++gx) {
                const float3 c = make_float3(
                    (static_cast<float>(gx) / exp2f(static_cast<float>(level - 1)) - 1.f) * scale + c0.x,
                    (static_cast<float>(gy) / exp2f(static_cast<float>(level - 1)) - 1.f) * scale + c0.y,
                    (static_cast<float>(gz) / exp2f(static_cast<float>(level - 1)) - 1.f) * scale + c0.z);
                const float3 d = make_float3(c.x - p.x, c.y - p.y, c.z - p.z);
                const float u = inv_sigma.x * (tx.x * d.x + tx.y * d.y + tx.z * d.z);
                const float v = inv_sigma.y * (ty.x * d.x + ty.y * d.y + ty.z * d.z);
                const float w = inv_sigma.y * (tz.x * d.x + tz.y * d.y + tz.z * d.z);
                const float dist_sq = (u * u) + (v * v) + (w * w);
                const float weight = op * expf(-0.5f * dist_sq);
                if (weight < 0.1f) continue;
                if (codes != nullptr) {
                    codes[k] = morton_encode(gx, gy, gz);
                    surfel_ids[k] = i;
                    ++k;
                } else {
                    ++count;
                }
            }
        }
    }
    if (codes == nullptr) counts[i] = count;
}

// One thread per grid corner: weighted mean of t tᵀ over the surfels listed in
// [begin, end) of the sorted pairs (t = strand direction). Corners whose total
// weight stays at or below 0.001 are left at zero and unmarked.
__global__ void corner_tensors_kernel(int n_corners, const uint64_t* __restrict__ corner_codes,
                                      const int64_t* __restrict__ begin,
                                      const int64_t* __restrict__ end,
                                      const int* __restrict__ surfel_ids,
                                      const float* __restrict__ means,
                                      const float* __restrict__ scales,
                                      const float* __restrict__ quats,
                                      const float* __restrict__ opacities, CornerGrid grid,
                                      bool tight, uint8_t* __restrict__ mask,
                                      float* __restrict__ tensors) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_corners) return;
    const int64_t first = begin[i];
    const int64_t todo = end[i] - first;
    if (todo == 0) return;
    const float3 c0 = grid.center;
    const int level = grid.level;
    const float scale = grid.scale;

    float xx = 0.f, yy = 0.f, zz = 0.f, xy = 0.f, xz = 0.f, yz = 0.f;
    float weight_sum = 0.f;
    const int3 idx = morton_decode(corner_codes[i]);
    const float3 c = make_float3(
        (static_cast<float>(idx.x) / exp2f(static_cast<float>(level - 1)) - 1.f) * scale + c0.x,
        (static_cast<float>(idx.y) / exp2f(static_cast<float>(level - 1)) - 1.f) * scale + c0.y,
        (static_cast<float>(idx.z) / exp2f(static_cast<float>(level - 1)) - 1.f) * scale + c0.z);
    float3 tx, ty, tz;
    for (int64_t j = 0; j < todo; ++j) {
        const int sid = surfel_ids[first + j];
        const float3 p = make_float3(means[3 * sid], means[3 * sid + 1], means[3 * sid + 2]);
        const float4 q =
            make_float4(quats[4 * sid], quats[4 * sid + 1], quats[4 * sid + 2], quats[4 * sid + 3]);
        const float2 s = make_float2(scales[2 * sid], scales[2 * sid + 1]);
        const float op = opacities[sid];
        float cell = scale / exp2f(static_cast<float>(level - 1));
        if (tight) cell *= 0.4f;
        const float2 inv_sigma = make_float2(1.f / fmaxf(s.x, cell), 1.f / fmaxf(s.y, cell));
        rotation_axes(q, tx, ty, tz);
        const float3 d = make_float3(c.x - p.x, c.y - p.y, c.z - p.z);
        const float u = inv_sigma.x * (tx.x * d.x + tx.y * d.y + tx.z * d.z);
        const float v = inv_sigma.y * (ty.x * d.x + ty.y * d.y + ty.z * d.z);
        const float w = inv_sigma.y * (tz.x * d.x + tz.y * d.y + tz.z * d.z);
        const float dist_sq = (u * u) + (v * v) + (w * w);
        const float weight = op * expf(-0.5f * dist_sq);
        if (weight < 0.1f) continue;
        xx += weight * tx.x * tx.x;
        yy += weight * tx.y * tx.y;
        zz += weight * tx.z * tx.z;
        xy += weight * tx.x * tx.y;
        xz += weight * tx.x * tx.z;
        yz += weight * tx.y * tx.z;
        weight_sum += weight;
    }
    if (weight_sum > 0.001f) {
        xx /= weight_sum;
        yy /= weight_sum;
        zz /= weight_sum;
        xy /= weight_sum;
        xz /= weight_sum;
        yz /= weight_sum;
        tensors[6 * i] = xx;
        tensors[6 * i + 1] = yy;
        tensors[6 * i + 2] = zz;
        tensors[6 * i + 3] = xy;
        tensors[6 * i + 4] = xz;
        tensors[6 * i + 5] = yz;
        mask[i] = 1;
    }
}

struct SurfelInputs {
    torch::Tensor means, scales, quats, opacities;
    int n;
};

SurfelInputs check_surfels(const torch::Tensor& means, const torch::Tensor& scales,
                           const torch::Tensor& quats, const torch::Tensor& opacities) {
    for (const auto* t : {&means, &scales, &quats, &opacities}) {
        STITCH_CHECK_CUDA(*t);
        STITCH_CHECK_DTYPE(*t, torch::kFloat32);
    }
    const int64_t n = means.size(0);
    TORCH_CHECK(means.dim() == 2 && means.size(1) == 3, "means must have shape [N, 3]");
    TORCH_CHECK(scales.dim() == 2 && scales.size(0) == n && scales.size(1) == 2,
                "scales must have shape [N, 2]");
    TORCH_CHECK(quats.dim() == 2 && quats.size(0) == n && quats.size(1) == 4,
                "quats must have shape [N, 4]");
    TORCH_CHECK(opacities.numel() == n, "opacities must have N elements");
    TORCH_CHECK(n < INT32_MAX, "too many surfels");
    return {means.contiguous(), scales.contiguous(), quats.contiguous(), opacities.contiguous(),
            static_cast<int>(n)};
}

// Exclusive prefix sum of int32 counts as int64, and the total.
std::pair<torch::Tensor, int64_t> exclusive_offsets(const torch::Tensor& counts) {
    const torch::Tensor inclusive = torch::cumsum(counts, 0, torch::kInt64);
    const int64_t total = inclusive.numel() ? inclusive[-1].item<int64_t>() : 0;
    return {inclusive - counts, total};
}

}  // namespace

torch::Tensor surfel_cells(const torch::Tensor& means, const torch::Tensor& scales,
                           const torch::Tensor& quats, const torch::Tensor& opacities,
                           const torch::Tensor& min_corner, double cell_size, bool debug) {
    const SurfelInputs s = check_surfels(means, scales, quats, opacities);
    TORCH_CHECK(min_corner.numel() == 3, "min_corner must have 3 elements");
    const c10::cuda::CUDAGuard guard(means.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const torch::Tensor corner = min_corner.to(means.device(), torch::kFloat32).contiguous();
    const float size = static_cast<float>(cell_size);
    const auto int_opts = means.options().dtype(torch::kInt32);
    if (s.n == 0) return torch::empty({0, 3}, int_opts);

    torch::Tensor counts = torch::zeros({s.n}, int_opts);
    cells_kernel<<<blocks_for(s.n), kThreads, 0, stream>>>(
        s.n, s.means.data_ptr<float>(), s.scales.data_ptr<float>(), s.quats.data_ptr<float>(),
        s.opacities.data_ptr<float>(), corner.data_ptr<float>(), size, nullptr,
        counts.data_ptr<int>(), nullptr);
    STITCH_KERNEL_CHECK(debug);

    const auto [offsets, total] = exclusive_offsets(counts);
    torch::Tensor cells = torch::empty({total, 3}, int_opts);
    if (total > 0) {
        cells_kernel<<<blocks_for(s.n), kThreads, 0, stream>>>(
            s.n, s.means.data_ptr<float>(), s.scales.data_ptr<float>(),
            s.quats.data_ptr<float>(), s.opacities.data_ptr<float>(), corner.data_ptr<float>(),
            size, offsets.data_ptr<int64_t>(), nullptr, cells.data_ptr<int>());
        STITCH_KERNEL_CHECK(debug);
    }
    return cells;
}

std::tuple<torch::Tensor, torch::Tensor> splat_surfels(
    const torch::Tensor& means, const torch::Tensor& scales, const torch::Tensor& quats,
    const torch::Tensor& opacities, const torch::Tensor& grid_center, double grid_scale,
    int64_t level, bool tight, const torch::Tensor& corner_codes, bool debug) {
    const SurfelInputs s = check_surfels(means, scales, quats, opacities);
    STITCH_CHECK_CUDA(corner_codes);
    STITCH_CHECK_DTYPE(corner_codes, torch::kInt64);
    TORCH_CHECK(grid_center.numel() == 3, "grid_center must have 3 elements");
    const c10::cuda::CUDAGuard guard(means.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const torch::Tensor codes = corner_codes.contiguous();
    const int64_t n_corners = codes.numel();
    TORCH_CHECK(n_corners < INT32_MAX, "too many corners");
    const torch::Tensor c = grid_center.to(torch::kCPU, torch::kFloat32).contiguous();
    const CornerGrid grid{make_float3(c[0].item<float>(), c[1].item<float>(), c[2].item<float>()),
                          static_cast<float>(grid_scale), static_cast<int>(level)};

    torch::Tensor mask = torch::zeros({n_corners}, means.options().dtype(torch::kUInt8));
    torch::Tensor tensors = torch::zeros({n_corners, 6}, means.options());
    if (s.n == 0 || n_corners == 0) return {mask, tensors};

    // (corner code, surfel) pairs in surfel order
    torch::Tensor counts = torch::zeros({s.n}, means.options().dtype(torch::kInt32));
    corners_kernel<<<blocks_for(s.n), kThreads, 0, stream>>>(
        s.n, s.means.data_ptr<float>(), s.scales.data_ptr<float>(), s.quats.data_ptr<float>(),
        s.opacities.data_ptr<float>(), grid, nullptr, counts.data_ptr<int>(), nullptr, nullptr);
    STITCH_KERNEL_CHECK(debug);
    const auto [offsets, total] = exclusive_offsets(counts);
    if (total == 0) return {mask, tensors};
    TORCH_CHECK(total < INT32_MAX, "too many surfel-corner pairs");
    const int n_pairs = static_cast<int>(total);
    torch::Tensor pair_codes = torch::empty({total}, codes.options());
    torch::Tensor pair_ids = torch::empty({total}, counts.options());
    corners_kernel<<<blocks_for(s.n), kThreads, 0, stream>>>(
        s.n, s.means.data_ptr<float>(), s.scales.data_ptr<float>(), s.quats.data_ptr<float>(),
        s.opacities.data_ptr<float>(), grid, offsets.data_ptr<int64_t>(), nullptr,
        reinterpret_cast<uint64_t*>(pair_codes.data_ptr<int64_t>()), pair_ids.data_ptr<int>());
    STITCH_KERNEL_CHECK(debug);

    // stable sort by corner code (radix sort is stable)
    torch::Tensor sorted_codes = torch::empty_like(pair_codes);
    torch::Tensor sorted_ids = torch::empty_like(pair_ids);
    const auto* keys_in = reinterpret_cast<const uint64_t*>(pair_codes.data_ptr<int64_t>());
    auto* keys_out = reinterpret_cast<uint64_t*>(sorted_codes.data_ptr<int64_t>());
    size_t temp_bytes = 0;
    C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, temp_bytes, keys_in, keys_out,
                                                   pair_ids.data_ptr<int>(),
                                                   sorted_ids.data_ptr<int>(), n_pairs, 0, 64,
                                                   stream));
    torch::Tensor temp =
        torch::empty({static_cast<int64_t>(temp_bytes)}, means.options().dtype(torch::kUInt8));
    C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp.data_ptr(), temp_bytes, keys_in, keys_out,
                                                   pair_ids.data_ptr<int>(),
                                                   sorted_ids.data_ptr<int>(), n_pairs, 0, 64,
                                                   stream));
    STITCH_KERNEL_CHECK(debug);
    pair_codes = torch::Tensor();
    pair_ids = torch::Tensor();
    temp = torch::Tensor();

    // each corner's range of pairs
    const torch::Tensor begin = torch::searchsorted(sorted_codes, codes);
    const torch::Tensor end = torch::searchsorted(sorted_codes, codes, /*out_int32=*/false,
                                                  /*right=*/true);
    corner_tensors_kernel<<<blocks_for(n_corners), kThreads, 0, stream>>>(
        static_cast<int>(n_corners), reinterpret_cast<const uint64_t*>(codes.data_ptr<int64_t>()),
        begin.data_ptr<int64_t>(), end.data_ptr<int64_t>(), sorted_ids.data_ptr<int>(),
        s.means.data_ptr<float>(), s.scales.data_ptr<float>(), s.quats.data_ptr<float>(),
        s.opacities.data_ptr<float>(), grid, tight, mask.data_ptr<uint8_t>(),
        tensors.data_ptr<float>());
    STITCH_KERNEL_CHECK(debug);
    return {mask, tensors};
}

}  // namespace stitch
