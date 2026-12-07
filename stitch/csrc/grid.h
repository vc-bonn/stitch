// SPDX-License-Identifier: MIT
//
// Sparse octree grids: Morton codes, lookup by code, and conversions between
// integer cell indices and world positions.
//
// A grid at octree level L divides the cube center ± scale into 2^L cells per
// axis (cell size = scale / 2^(L-1)). Cell (i, j, k) has its lower corner at
// index (i, j, k) of the corner (dual) grid, so cells and their lower corners
// share integer indices and Morton codes.

#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace stitch {

// Spreads the lowest 21 bits of v so that two zero bits follow each bit.
inline __host__ __device__ uint64_t spread_bits(uint32_t v) {
    uint64_t x = v & 0x1fffff;
    x = (x | (x << 32)) & 0x1f00000000ffff;
    x = (x | (x << 16)) & 0x1f0000ff0000ff;
    x = (x | (x << 8)) & 0x100f00f00f00f00f;
    x = (x | (x << 4)) & 0x10c30c30c30c30c3;
    x = (x | (x << 2)) & 0x1249249249249249;
    return x;
}

// Inverse of spread_bits: gathers every third bit into a 21-bit integer.
inline __host__ __device__ uint32_t compact_bits(uint64_t x) {
    x &= 0x1249249249249249;
    x = (x | (x >> 2)) & 0x10c30c30c30c30c3;
    x = (x | (x >> 4)) & 0x100f00f00f00f00f;
    x = (x | (x >> 8)) & 0x001f0000ff0000ff;
    x = (x | (x >> 16)) & 0x001f00000000ffff;
    x = (x | (x >> 32)) & 0x1fffff;
    return (uint32_t)x;
}

// Morton code of integer indices, the same codes as kaolin's points_to_morton:
// within each bit triplet x is the highest bit, then y, then z (lowest).
inline __host__ __device__ uint64_t morton_encode(int x, int y, int z) {
    return spread_bits((uint32_t)z) | (spread_bits((uint32_t)y) << 1) |
           (spread_bits((uint32_t)x) << 2);
}

inline __host__ __device__ int3 morton_decode(uint64_t code) {
    int3 p;
    p.z = compact_bits(code);
    p.y = compact_bits(code >> 1);
    p.x = compact_bits(code >> 2);
    return p;
}

// Index of `code` in the sorted array `codes` of length n, -1 if absent.
inline __host__ __device__ int find_code(uint64_t code, const uint64_t* codes, int n) {
    int low = 0;
    int high = n - 1;
    while (low <= high) {
        const int mid = low + (high - low) / 2;
        const uint64_t value = codes[mid];
        if (value == code) return mid;
        if (value < code)
            low = mid + 1;
        else
            high = mid - 1;
    }
    return -1;
}

inline __host__ __device__ int find_index(const int3& idx, const uint64_t* codes, int n) {
    return find_code(morton_encode(idx.x, idx.y, idx.z), codes, n);
}

// World position of the centre of cell `idx`.
inline __host__ __device__ float3 cell_center(const int3& idx, const float* center, float scale,
                                              int level) {
    return make_float3(
        ((static_cast<float>(idx.x) + 0.5f) / exp2f(static_cast<float>(level - 1)) - 1.f) * scale +
            center[0],
        ((static_cast<float>(idx.y) + 0.5f) / exp2f(static_cast<float>(level - 1)) - 1.f) * scale +
            center[1],
        ((static_cast<float>(idx.z) + 0.5f) / exp2f(static_cast<float>(level - 1)) - 1.f) * scale +
            center[2]);
}

// World position of corner `idx` (= lower corner of cell `idx`).
inline __host__ __device__ float3 corner_position(const int3& idx, const float* center,
                                                  float scale, int level) {
    return make_float3(
        (static_cast<float>(idx.x) / exp2f(static_cast<float>(level - 1)) - 1.f) * scale +
            center[0],
        (static_cast<float>(idx.y) / exp2f(static_cast<float>(level - 1)) - 1.f) * scale +
            center[1],
        (static_cast<float>(idx.z) / exp2f(static_cast<float>(level - 1)) - 1.f) * scale +
            center[2]);
}

// Indices of the cell containing position p.
inline __host__ __device__ int3 cell_of(const float3& p, const float* center, float scale,
                                        int level) {
    return make_int3(
        floorf(exp2f(static_cast<float>(level - 1)) * ((p.x - center[0]) / scale + 1.f)),
        floorf(exp2f(static_cast<float>(level - 1)) * ((p.y - center[1]) / scale + 1.f)),
        floorf(exp2f(static_cast<float>(level - 1)) * ((p.z - center[2]) / scale + 1.f)));
}

inline __host__ __device__ int3 offset(const int3& idx, int dx, int dy, int dz) {
    return make_int3(idx.x + dx, idx.y + dy, idx.z + dz);
}

}  // namespace stitch
