// SPDX-License-Identifier: MIT
//
// Structure tensors on the corner grid (host code): trilinear interpolation and
// the main direction by power iteration.

#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "common.h"
#include "grid.h"

namespace stitch {

// Symmetric 3x3 tensor [[a, d, e], [d, b, f], [e, f, c]], stored per corner in
// the order (a, b, c, d, e, f) = (xx, yy, zz, xy, xz, yz).
struct StructureTensor {
    float a = 0.f, b = 0.f, c = 0.f, d = 0.f, e = 0.f, f = 0.f;

    float trace() const { return a + b + c; }

    bool has_nan() const {
        return std::isnan(a) || std::isnan(b) || std::isnan(c) || std::isnan(d) ||
               std::isnan(e) || std::isnan(f);
    }

    static StructureTensor load(const float* s_grid, int i) {
        StructureTensor s;
        s.a = s_grid[i * 6 + 0];
        s.b = s_grid[i * 6 + 1];
        s.c = s_grid[i * 6 + 2];
        s.d = s_grid[i * 6 + 3];
        s.e = s_grid[i * 6 + 4];
        s.f = s_grid[i * 6 + 5];
        return s;
    }
};

// A sparse corner grid with one structure tensor per corner.
struct TensorGrid {
    const uint64_t* codes;  // sorted Morton codes of the corners
    int size;
    const float* s;  // [size, 6]
    const float* center;
    float scale;
    int level;
    int power_iterations;  // of main_direction
    bool debug;

    int find(const int3& idx) const { return find_index(idx, codes, size); }
    int3 cell_of(const float3& p) const { return stitch::cell_of(p, center, scale, level); }
    float3 cell_center(const int3& idx) const {
        return stitch::cell_center(idx, center, scale, level);
    }
    float cell_size() const { return scale / exp2f(static_cast<float>(level - 1)); }

    // Trilinear interpolation at p inside cell `idx`; corners missing from the
    // grid contribute nothing, weights below 1e-6 are skipped.
    StructureTensor interpolate(const int3& idx, const float3& p) const {
        StructureTensor out;
        const float3 lower = corner_position(idx, center, scale, level);
        const float cell = scale / exp2f(static_cast<float>(level - 1));
        const float3 t = make_float3((p.x - lower.x) / cell, (p.y - lower.y) / cell,
                                     (p.z - lower.z) / cell);
        const float3 t1 = make_float3(1.0f - t.x, 1.0f - t.y, 1.0f - t.z);
        for (int dx = 0; dx < 2; ++dx) {
            const float wx = dx == 0 ? t1.x : t.x;
            for (int dy = 0; dy < 2; ++dy) {
                const float wy = dy == 0 ? t1.y : t.y;
                for (int dz = 0; dz < 2; ++dz) {
                    const float wz = dz == 0 ? t1.z : t.z;
                    const float w = wx * wy * wz;
                    if (w < 1e-6f) continue;
                    const int i = find(offset(idx, dx, dy, dz));
                    STITCH_ASSERT(i < size, "corner index out of range", debug);
                    if (i != -1) {
                        out.a += s[i * 6 + 0] * w;
                        out.b += s[i * 6 + 1] * w;
                        out.c += s[i * 6 + 2] * w;
                        out.d += s[i * 6 + 3] * w;
                        out.e += s[i * 6 + 4] * w;
                        out.f += s[i * 6 + 5] * w;
                    }
                }
            }
        }
        STITCH_ASSERT(!out.has_nan(), "interpolated structure tensor contains NaN", debug);
        return out;
    }

    // Main direction of s by power iteration starting from `dir` (updated in
    // place, unit length). The direction's sign is arbitrary.
    void main_direction(const StructureTensor& t, float3& dir) const {
        STITCH_ASSERT(t.trace() >= 0.0f, "negative trace: the tensor is not PSD", debug);
        if (power_iterations == 3) {  // the default, unrolled (hot path of the tracers)
            power_step(t, dir);
            power_step(t, dir);
            power_step(t, dir);
        } else {
            for (int it = 0; it < power_iterations; ++it) power_step(t, dir);
        }
    }

  private:
    void power_step(const StructureTensor& t, float3& dir) const {
        const float x = t.a * dir.x + t.d * dir.y + t.e * dir.z;
        const float y = t.d * dir.x + t.b * dir.y + t.f * dir.z;
        const float z = t.e * dir.x + t.f * dir.y + t.c * dir.z;
        const float n = sqrtf(x * x + y * y + z * z + 1e-8f);
        dir.x = x / n;
        dir.y = y / n;
        dir.z = z / n;
        STITCH_ASSERT(n > 1e-4f, "power iteration collapsed to zero", debug);
    }
};

}  // namespace stitch
