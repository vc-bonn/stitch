// SPDX-License-Identifier: MIT
//
// Direction disambiguation of the structure-tensor field (CPU, OpenMP).
//
// A structure tensor gives an orientation without a sign. The traced strands
// of the optimisation give signs:
//
// 1. Voting: every segment of a strand votes on the 8 corners around its end
//    point (surface corners only). The first vote on a corner sets its
//    reference direction (the tensor's main direction, started from the
//    segment direction); later votes count as for or against it.
// 2. Consensus: the majority decides the sign; the confidence is
//    |for - against| / votes, scaled by 1 - exp(-votes / 20) (1 above 80
//    votes). Corners without votes get 0 / 0 = NaN (such corners are never read
//    with a non-zero direction).
// 3. Propagation: from every confident surface corner a short segment is
//    traced along the field (both ways, one cell per step, stopping at
//    non-surface corners, low trace or sharp turns); along it, the seed's
//    confidence, decayed by 0.99 per step, overrides weaker aligned corners of
//    the 3x3x3 neighbourhood and flips them if they point backwards.
//
// The order in which threads vote and propagate is not fixed, so results can
// vary between runs unless a single thread is used.

#include <omp.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "common.h"
#include "grid.h"
#include "ops.h"
#include "structure_tensor.h"
#include "vec.h"

namespace stitch {
namespace {

namespace params {
// orientations with |cos| above this are considered aligned
constexpr float cosine_similarity_threshold = 0.98f;
// a propagation segment stops at a turn with |cos| below this
constexpr float tracing_cosine_similarity_threshold = 0.8f;
// decay of the propagated confidence per step
constexpr float infection_decay = 0.99f;
// vote counts of the confidence's significance
constexpr int votes_for_authority = 20;
constexpr int votes_for_full_significance = 80;
// a strand is invalid if its confidence-weighted alignment is below this
constexpr float invalid_score_threshold = -0.2f;
// corners below this confidence neither seed propagation nor count as violations
constexpr float confidence_threshold = 0.1f;
}  // namespace params

// Per-corner votes and the resulting direction and confidence.
struct Consensus {
    std::vector<unsigned int> votes_for;
    std::vector<unsigned int> votes_against;
    std::vector<float3> dirs;
    std::vector<float> confidences;
    std::unique_ptr<std::atomic_flag[]> locks;

    explicit Consensus(size_t n)
        : votes_for(n, 0), votes_against(n, 0), dirs(n, {0.0f, 0.0f, 0.0f}), confidences(n, 0.0f) {
        locks = std::make_unique<std::atomic_flag[]>(n);
        for (size_t i = 0; i < n; ++i) locks[i].clear();
    }

    void lock(int i) {
        while (locks[i].test_and_set(std::memory_order_acquire)) {
        }
    }
    void unlock(int i) { locks[i].clear(std::memory_order_release); }
};

// Strands [N, V, 3] with per-vertex validity [N, V] (valid if >= 0.5).
struct StrandBatch {
    const float* points;
    const float* valid;
    int count;
    int vertices;

    bool segment_valid(int s, int v) const {
        return !(valid[s * vertices + v - 1] < 0.5f || valid[s * vertices + v] < 0.5f);
    }
    float3 point(int s, int v) const {
        const float* p = points + (s * vertices + v) * 3;
        return {p[0], p[1], p[2]};
    }
};

void collect_votes(const TensorGrid& grid, const uint8_t* surface, const StrandBatch& strands,
                   Consensus& consensus, int threads) {
#pragma omp parallel for num_threads(threads) schedule(dynamic)
    for (int s = 0; s < strands.count; ++s) {
        for (int v = 1; v < strands.vertices; ++v) {
            if (!strands.segment_valid(s, v)) continue;
            const float3 p_prev = strands.point(s, v - 1);
            const float3 p_curr = strands.point(s, v);
            const float3 seg = normalize(sub(p_curr, p_prev));
            const int3 cell = grid.cell_of(p_curr);
            for (int dz = 0; dz <= 1; ++dz) {
                for (int dy = 0; dy <= 1; ++dy) {
                    for (int dx = 0; dx <= 1; ++dx) {
                        const int i = grid.find(offset(cell, dx, dy, dz));
                        STITCH_ASSERT(i >= -1 && i < grid.size, "invalid corner index",
                                      grid.debug);
                        if (i == -1 || surface[i] != 1) continue;
                        float3 dir = seg;
                        grid.main_direction(StructureTensor::load(grid.s, i), dir);
                        consensus.lock(i);
                        if (consensus.votes_for[i] == 0 && consensus.votes_against[i] == 0) {
                            consensus.dirs[i] = dir;  // first vote: reference direction
                            consensus.votes_for[i] = 1;
                        } else if (dot(consensus.dirs[i], dir) >= 0.0f) {
                            consensus.votes_for[i]++;
                        } else {
                            consensus.votes_against[i]++;
                        }
                        consensus.unlock(i);
                    }
                }
            }
        }
    }
}

void resolve_consensus(int n, Consensus& consensus, int* total_votes, int threads) {
#pragma omp parallel for num_threads(threads) schedule(dynamic)
    for (int i = 0; i < n; ++i) {
        const unsigned int pos = consensus.votes_for[i];
        const unsigned int neg = consensus.votes_against[i];
        const unsigned int total = pos + neg;
        total_votes[i] = total;
        if (neg > pos) {
            consensus.dirs[i].x *= -1.0f;
            consensus.dirs[i].y *= -1.0f;
            consensus.dirs[i].z *= -1.0f;
        }
        const float significance =
            (total > params::votes_for_full_significance)
                ? 1.f
                : 1.f - expf(-(float)total / (float)params::votes_for_authority);
        const float confidence =
            static_cast<float>(std::abs((int)pos - (int)neg)) / static_cast<float>(total);
        consensus.confidences[i] = confidence * significance;
    }
}

// Traces a segment through surface corners from the cell `seed` along the
// field, one cell size per step, forwards then backwards. Returns the index of
// the seed in `vertices` (= number of backward vertices).
int trace_surface_segment(const TensorGrid& grid, const uint8_t* surface, const int3& seed,
                          const float3& seed_dir, int steps, std::vector<float3>& vertices) {
    const float3 seed_pos = grid.cell_center(seed);
    vertices.push_back(seed_pos);
    StructureTensor t = grid.interpolate(seed, seed_pos);
    if (t.trace() < 0.5f) return 0;
    float3 start_dir = seed_dir;
    grid.main_direction(t, start_dir);
    const float step = grid.cell_size();

    int forward_length = 0;
    for (const float sign : {1.f, -1.f}) {
        float3 pos = seed_pos;
        float3 dir = start_dir;
        for (int s = 0; s < steps; ++s) {
            const float3 next = make_float3(pos.x + sign * dir.x * step, pos.y + sign * dir.y * step,
                                            pos.z + sign * dir.z * step);
            const int3 cell = grid.cell_of(next);
            const int i = grid.find(cell);
            STITCH_ASSERT(i >= -1 && i < grid.size, "invalid corner index", grid.debug);
            // stop when the step leaves the grid or the surface
            if (i == -1 || surface[i] != 1) break;
            t = grid.interpolate(cell, next);
            if (t.trace() < 0.5f) break;
            float3 next_dir = dir;
            grid.main_direction(t, next_dir);
            if (fabsf(dot(next_dir, dir)) < params::tracing_cosine_similarity_threshold) break;
            if (sign > 0.f)
                vertices.push_back(next);
            else
                vertices.insert(vertices.begin(), next);
            pos = next;
            dir = next_dir;
        }
        if (sign > 0.f) forward_length = (int)vertices.size();
    }
    return (int)vertices.size() - forward_length;
}

void propagate(const TensorGrid& grid, const uint8_t* surface, int steps, Consensus& consensus,
               bool keep_segments, std::vector<std::vector<float3>>& segments, int threads) {
    const std::vector<float> seed_confidences = consensus.confidences;
#pragma omp parallel for num_threads(threads) schedule(dynamic)
    for (int i = 0; i < grid.size; ++i) {
        if (surface[i] != 1) continue;
        if (seed_confidences[i] < params::confidence_threshold) continue;
        const float authority = seed_confidences[i];
        const float3 seed_dir = consensus.dirs[i];
        if (norm(seed_dir) < 1.e-3f) continue;

        std::vector<float3> vertices;
        const int seed_index = trace_surface_segment(grid, surface, morton_decode(grid.codes[i]),
                                                     seed_dir, steps, vertices);
        if (vertices.size() <= 2) continue;
        if (keep_segments) {
#pragma omp critical(stitch_segments)
            segments.push_back(vertices);
        }

        for (int v = 1; v < (int)vertices.size(); ++v) {
            const float3 seg = normalize(sub(vertices[v], vertices[v - 1]));
            const int3 cell = grid.cell_of(vertices[v]);
            const float decay = std::pow(params::infection_decay, std::abs(v - seed_index));
            const float trace_authority = authority * decay;
            for (int dx = -1; dx < 2; ++dx) {
                for (int dy = -1; dy < 2; ++dy) {
                    for (int dz = -1; dz < 2; ++dz) {
                        const int j = grid.find(offset(cell, dx, dy, dz));
                        STITCH_ASSERT(j < grid.size, "corner index out of range", grid.debug);
                        if (j == -1) continue;
                        consensus.lock(j);
                        if (trace_authority > consensus.confidences[j]) {
                            float3 dir = consensus.dirs[j];
                            const float d = dot(dir, seg);
                            if (fabsf(d) > params::cosine_similarity_threshold) {
                                consensus.confidences[j] = trace_authority;
                                if (d < 0.f) {
                                    dir.x *= -1.f;
                                    dir.y *= -1.f;
                                    dir.z *= -1.f;
                                    consensus.dirs[j] = dir;
                                }
                            }
                        }
                        consensus.unlock(j);
                    }
                }
            }
        }
    }
}

struct CommonInputs {
    torch::Tensor codes, surface, center;
    int n_corners;
};

CommonInputs check_common(const torch::Tensor& corner_codes, const torch::Tensor& surface,
                          const torch::Tensor& grid_center) {
    STITCH_CHECK_CPU(corner_codes);
    STITCH_CHECK_DTYPE(corner_codes, torch::kInt64);
    STITCH_CHECK_CPU(surface);
    STITCH_CHECK_DTYPE(surface, torch::kUInt8);
    STITCH_CHECK_CPU(grid_center);
    STITCH_CHECK_DTYPE(grid_center, torch::kFloat32);
    TORCH_CHECK(surface.numel() == corner_codes.numel(), "surface must have one flag per corner");
    TORCH_CHECK(grid_center.numel() == 3, "grid_center must have 3 elements");
    TORCH_CHECK(corner_codes.numel() < INT32_MAX, "too many corners");
    return {corner_codes.contiguous(), surface.contiguous(), grid_center.contiguous(),
            static_cast<int>(corner_codes.numel())};
}

StrandBatch check_strands(const torch::Tensor& strands, const torch::Tensor& valid,
                          torch::Tensor& strands_c, torch::Tensor& valid_c) {
    STITCH_CHECK_CPU(strands);
    STITCH_CHECK_DTYPE(strands, torch::kFloat32);
    STITCH_CHECK_CPU(valid);
    STITCH_CHECK_DTYPE(valid, torch::kFloat32);
    TORCH_CHECK(strands.dim() == 3 && strands.size(2) == 3, "strands must have shape [N, V, 3]");
    TORCH_CHECK(valid.numel() == strands.size(0) * strands.size(1),
                "valid must have shape [N, V]");
    strands_c = strands.contiguous();
    valid_c = valid.contiguous();
    return {strands_c.data_ptr<float>(), valid_c.data_ptr<float>(),
            static_cast<int>(strands.size(0)), static_cast<int>(strands.size(1))};
}

// Thread count of a parallel region: the given one, or OpenMP's default.
int thread_count(int64_t num_threads) {
    return num_threads > 0 ? static_cast<int>(num_threads) : omp_get_max_threads();
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
resolve_directions(const torch::Tensor& corner_codes, const torch::Tensor& surface,
                   const torch::Tensor& s_grid, const torch::Tensor& strands,
                   const torch::Tensor& valid, const torch::Tensor& grid_center,
                   double grid_scale, int64_t level, int64_t segment_steps,
                   int64_t power_iterations, bool keep_segments, int64_t num_threads, bool debug) {
    const CommonInputs in = check_common(corner_codes, surface, grid_center);
    STITCH_CHECK_CPU(s_grid);
    STITCH_CHECK_DTYPE(s_grid, torch::kFloat32);
    TORCH_CHECK(s_grid.numel() == 6 * corner_codes.numel(), "s_grid must have shape [N, 6]");
    torch::Tensor strands_c, valid_c;
    const StrandBatch batch = check_strands(strands, valid, strands_c, valid_c);
    const torch::Tensor s = s_grid.contiguous();
    const TensorGrid grid{reinterpret_cast<const uint64_t*>(in.codes.data_ptr<int64_t>()),
                          in.n_corners,
                          s.data_ptr<float>(),
                          in.center.data_ptr<float>(),
                          static_cast<float>(grid_scale),
                          static_cast<int>(level),
                          static_cast<int>(power_iterations),
                          debug};
    const uint8_t* surf = in.surface.data_ptr<uint8_t>();
    const int threads = thread_count(num_threads);

    Consensus consensus(in.n_corners);
    torch::Tensor total_votes = torch::zeros({in.n_corners}, torch::kInt32);
    collect_votes(grid, surf, batch, consensus, threads);
    resolve_consensus(in.n_corners, consensus, total_votes.data_ptr<int>(), threads);
    std::vector<std::vector<float3>> segments;
    propagate(grid, surf, static_cast<int>(segment_steps), consensus, keep_segments, segments,
              threads);

    torch::Tensor field = torch::empty({in.n_corners, 3}, torch::kFloat32);
    torch::Tensor confidences = torch::empty({in.n_corners}, torch::kFloat32);
    float* f = field.data_ptr<float>();
    float* c = confidences.data_ptr<float>();
    for (int i = 0; i < in.n_corners; ++i) {
        f[3 * i] = consensus.dirs[i].x;
        f[3 * i + 1] = consensus.dirs[i].y;
        f[3 * i + 2] = consensus.dirs[i].z;
        c[i] = consensus.confidences[i];
    }
    int64_t n_points = 0;
    for (const auto& seg : segments) n_points += static_cast<int64_t>(seg.size());
    torch::Tensor seg_points = torch::empty({n_points, 3}, torch::kFloat32);
    torch::Tensor seg_counts = torch::empty({static_cast<int64_t>(segments.size())}, torch::kInt32);
    float* sp = seg_points.data_ptr<float>();
    int* sc = seg_counts.data_ptr<int>();
    int64_t k = 0;
    for (size_t j = 0; j < segments.size(); ++j) {
        for (const float3& p : segments[j]) {
            sp[3 * k] = p.x;
            sp[3 * k + 1] = p.y;
            sp[3 * k + 2] = p.z;
            ++k;
        }
        sc[j] = static_cast<int>(segments[j].size());
    }
    return {field, confidences, total_votes, seg_points, seg_counts};
}

torch::Tensor invalid_direction_strands(const torch::Tensor& field, const torch::Tensor& confidences,
                                        const torch::Tensor& corner_codes,
                                        const torch::Tensor& surface, const torch::Tensor& strands,
                                        const torch::Tensor& valid,
                                        const torch::Tensor& grid_center, double grid_scale,
                                        int64_t level, int64_t num_threads, bool debug) {
    const CommonInputs in = check_common(corner_codes, surface, grid_center);
    for (const auto* t : {&field, &confidences}) {
        STITCH_CHECK_CPU(*t);
        STITCH_CHECK_DTYPE(*t, torch::kFloat32);
    }
    TORCH_CHECK(field.numel() == 3 * corner_codes.numel(), "field must have shape [N, 3]");
    TORCH_CHECK(confidences.numel() == corner_codes.numel(), "confidences must have N elements");
    torch::Tensor strands_c, valid_c;
    const StrandBatch batch = check_strands(strands, valid, strands_c, valid_c);
    const torch::Tensor fc = field.contiguous();
    const torch::Tensor cc = confidences.contiguous();
    const float* dirs = fc.data_ptr<float>();
    const float* conf = cc.data_ptr<float>();
    const uint64_t* codes = reinterpret_cast<const uint64_t*>(in.codes.data_ptr<int64_t>());
    const uint8_t* surf = in.surface.data_ptr<uint8_t>();
    const float* center = in.center.data_ptr<float>();
    const float scale = static_cast<float>(grid_scale);
    const int lvl = static_cast<int>(level);
    const int threads = thread_count(num_threads);

    torch::Tensor invalid = torch::zeros({batch.count}, torch::kBool);
    bool* out = invalid.data_ptr<bool>();
#pragma omp parallel for num_threads(threads) schedule(dynamic)
    for (int s = 0; s < batch.count; ++s) {
        float alignment = 0.0f;
        float weight = 0.0f;
        for (int v = 1; v < batch.vertices; ++v) {
            if (!batch.segment_valid(s, v)) continue;
            const float3 p_prev = batch.point(s, v - 1);
            const float3 p_curr = batch.point(s, v);
            const float3 seg = normalize(sub(p_curr, p_prev));
            const int3 cell = cell_of(p_curr, center, scale, lvl);
            for (int dz = 0; dz <= 1; ++dz) {
                for (int dy = 0; dy <= 1; ++dy) {
                    for (int dx = 0; dx <= 1; ++dx) {
                        const int i = find_index(offset(cell, dx, dy, dz), codes, in.n_corners);
                        STITCH_ASSERT(i >= -1 && i < in.n_corners, "invalid corner index", debug);
                        if (i == -1 || surf[i] != 1) continue;
                        const float3 dir = {dirs[3 * i], dirs[3 * i + 1], dirs[3 * i + 2]};
                        const float c = conf[i];
                        alignment += dot(seg, dir) * c;
                        weight += c;
                    }
                }
            }
        }
        // a strand without any confidence weight counts as noise (invalid)
        out[s] = !(weight > 1.e-4f) || (alignment / weight < params::invalid_score_threshold);
    }
    return invalid;
}

}  // namespace stitch
