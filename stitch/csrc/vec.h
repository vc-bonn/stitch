// SPDX-License-Identifier: MIT
//
// Small float3 helpers used on the host (OpenMP code) and the device.

#pragma once

#include <cuda_runtime.h>

#include <cmath>

namespace stitch {

inline __host__ __device__ float dot(const float3& a, const float3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline __host__ __device__ float3 cross(const float3& a, const float3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

// Length with a small epsilon, so that the zero vector has length 1e-4.
inline __host__ __device__ float norm(const float3& v) {
    return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z + 1e-8f);
}

inline __host__ __device__ float3 normalize(const float3& v) {
    const float inv = 1.0f / norm(v);
    return {v.x * inv, v.y * inv, v.z * inv};
}

// a + t (b - a)
inline __host__ __device__ float3 lerp(const float3& a, const float3& b, float t) {
    return {a.x + t * (b.x - a.x), a.y + t * (b.y - a.y), a.z + t * (b.z - a.z)};
}

inline __host__ __device__ float3 scaled(const float3& v, float s) {
    return {v.x * s, v.y * s, v.z * s};
}

inline __host__ __device__ float3 sub(const float3& a, const float3& b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

// Two unit vectors b1, b2 completing the unit vector n to an orthonormal basis.
inline __host__ __device__ void orthonormal_basis(const float3& n, float3& b1, float3& b2) {
    const float3 x_axis = {1.f, 0.f, 0.f};
    const float3 y_axis = {0.f, 1.f, 0.f};
    b1 = fabsf(n.x) > 0.9f ? normalize(cross(n, y_axis)) : normalize(cross(n, x_axis));
    b2 = normalize(cross(n, b1));
}

}  // namespace stitch
