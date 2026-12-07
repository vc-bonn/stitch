// SPDX-License-Identifier: MIT
//
// Strand tracing in the fine structure-tensor field (CPU, OpenMP).
//
// Two passes, both growing strands by Euler steps along the field's main
// direction with a look-ahead (cone search when the field ahead is thin) and
// momentum smoothing at sharp turns:
//
// 1. tip to root: from every surface cell that no accepted strand has covered
//    yet, a strand is grown both ways and kept if exactly one end lies on the
//    scalp (that end becomes the root). Runs in parallel; which of two
//    overlapping strands is accepted depends on the thread timing.
// 2. root to tip: from scalp corners that are not within one follicle spacing
//    of an earlier root, a strand is grown away from the scalp (twice the step
//    limit). Runs on one thread, in corner order.
//
// Every candidate has its low-density tip pruned and its part inside the head
// cut off (or is dropped if it tunnels through the head away from the scalp),
// may be checked against the disambiguated coarse direction field, must be at
// least 6 mm long, and is rejected if more than half of its surface cells are
// already covered by accepted strands. Accepted strands mark their surface
// cells and the cells' 26 neighbours as covered.
//
// Output: root-to-tip strands first, then tip-to-root strands, each from root
// to tip.

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "common.h"
#include "grid.h"
#include "ops.h"
#include "structure_tensor.h"
#include "vec.h"

namespace stitch {
namespace {

namespace params {
// scalp corners closer than this to an earlier root are not used as roots
constexpr float follicle_spacing = 0.001f;
// root-to-tip strands may stop at the scalp only after this many steps
constexpr int min_steps_before_scalp = 10;
// look-ahead distance in steps, and the trace below which the cone search runs
constexpr float look_ahead_factor = 2.f;
constexpr float min_look_ahead_trace = 0.5f;
// cone search: rings up to the maximum angle, samples per ring
constexpr int cone_rings = 5;
constexpr float max_cone_angle_degree = 10.0f;
constexpr int samples_per_ring = 6;
// momentum smoothing when the direction turns by more than acos(0.98)
constexpr float momentum_alpha = 0.1f;
constexpr float momentum_cosine_trigger = 0.98f;
// tip pruning: kink angle and number of tip vertices examined
constexpr float max_tip_deviation_degree = 35.0f;
constexpr int max_tip_vertices = 10;
// strands with more than this fraction of covered surface cells are rejected
constexpr float max_overlap_ratio = 0.5f;
// minimum strand length (metres)
constexpr float min_strand_length = 0.006f;
// direction check against the disambiguated field
constexpr float confidence_threshold = 0.1f;
constexpr int max_violations = 50;
constexpr float invalid_score_threshold = -0.2f;
}  // namespace params

// Flags of the fine corners (input bits 0 and 4, the others set while tracing).
enum CornerFlag : uint8_t {
    kOnScalp = 1 << 0,
    kNearRoot = 1 << 1,
    kRoot = 1 << 2,
    kInsideHead = 1 << 4,
};
// Flag of the surface cells.
constexpr uint8_t kCovered = 1 << 3;

enum class StrandType { kInvalid, kStray, kSingleRoot, kLoop };

constexpr float kPi = 3.14159265f;

struct Tracer {
    TensorGrid fine;            // fine corners and their structure tensors
    uint8_t* flags;             // per fine corner (CornerFlag)
    const float* normals;       // per fine corner, scalp normals
    const uint64_t* surface;    // sorted codes of the surface cells (seeds)
    int n_surface;
    uint8_t* covered;           // per surface cell
    const uint64_t* coarse;     // sorted codes of the coarse corners
    int n_coarse;
    const float* field;         // disambiguated directions per coarse corner
    const float* confidences;   // per coarse corner
    int coarse_level;
    float step;
    bool check_directions;
    bool debug;

    int find_surface(const int3& idx) const { return find_index(idx, surface, n_surface); }

    // Interpolated tensor at `from + dir * distance`; returns its trace.
    float look_ahead(float distance, const float3& dir, const float3& from, float3& pos,
                     StructureTensor& t, int3& cell) const {
        pos.x = from.x + dir.x * distance;
        pos.y = from.y + dir.y * distance;
        pos.z = from.z + dir.z * distance;
        cell = fine.cell_of(pos);
        t = fine.interpolate(cell, pos);
        return t.trace();
    }

    // Grows a strand from start_pos (inside start_cell) along start_dir
    // (backwards if !forward), appending the vertices and their surface-cell
    // indices (-1 outside the surface). Stops in empty space, after max_steps,
    // or on the scalp once more than min_steps steps are done.
    void grow(const int3& start_cell, const float3& start_pos, const float3& start_dir,
              bool forward, int max_steps, std::vector<float3>& points, std::vector<int>& indices,
              int min_steps = -1) const {
        int3 cell = start_cell;
        float3 pos = start_pos;
        float3 last_pos = pos;
        // backwards: both the growth and the first look-ahead go against start_dir
        float3 last_dir = scaled(start_dir, forward ? 1.f : -1.f);
        float3 dir = last_dir;
        float3 next_dir{};
        StructureTensor t;
        const float look_distance = step * params::look_ahead_factor;

        for (int s = 0; s < max_steps; ++s) {
            const float ahead = look_ahead(look_distance, dir, last_pos, pos, t, cell);
            if (ahead < params::min_look_ahead_trace) {
                // cone search around the last direction: maximise trace x alignment
                float3 best_dir = last_dir;
                StructureTensor t_sample;
                float3 p_sample{};
                int3 c_sample{};
                float best = look_ahead(look_distance, last_dir, last_pos, p_sample, t_sample,
                                        c_sample) * 1.f;
                float3 u, v;
                orthonormal_basis(last_dir, u, v);
                for (int ring = 0; ring < params::cone_rings; ++ring) {
                    const float theta = kPi * ((ring + 1) / (float)params::cone_rings) *
                                        (params::max_cone_angle_degree / 180.f);
                    const float alignment = cosf(theta);
                    for (int k = 0; k < params::samples_per_ring; ++k) {
                        const float phi = (2.0f * kPi * k) / (float)params::samples_per_ring;
                        float3 sample;
                        sample.x = last_dir.x * cosf(theta) +
                                   (u.x * cosf(phi) + v.x * sinf(phi)) * sinf(theta);
                        sample.y = last_dir.y * cosf(theta) +
                                   (u.y * cosf(phi) + v.y * sinf(phi)) * sinf(theta);
                        sample.z = last_dir.z * cosf(theta) +
                                   (u.z * cosf(phi) + v.z * sinf(phi)) * sinf(theta);
                        const float score =
                            look_ahead(look_distance, sample, last_pos, p_sample, t_sample,
                                       c_sample) *
                            alignment;
                        if (score > best) {
                            best = score;
                            best_dir = sample;
                        }
                    }
                }
                if (!(best > 1e-4f)) return;
                next_dir = best_dir;
            } else if (dot(dir, last_dir) < params::momentum_cosine_trigger) {
                // sharp turn, possibly a crossing strand: mostly keep the last direction
                next_dir = normalize(lerp(last_dir, dir, params::momentum_alpha));
            } else {
                next_dir = dir;
            }

            // Euler step
            pos.x = last_pos.x + next_dir.x * step;
            pos.y = last_pos.y + next_dir.y * step;
            pos.z = last_pos.z + next_dir.z * step;
            cell = fine.cell_of(pos);
            t = fine.interpolate(cell, pos);
            if (t.trace() < 1e-4f) return;  // empty space
            fine.main_direction(t, dir);
            if (dot(dir, last_dir) < 0) dir = scaled(dir, -1.f);

            points.push_back(pos);
            last_pos = pos;
            last_dir = next_dir;

            const int surface_index = find_surface(cell);
            STITCH_ASSERT(surface_index >= -1 && surface_index < n_surface,
                          "invalid surface cell index", debug);
            indices.push_back(surface_index);
            const int corner = fine.find(cell);
            STITCH_ASSERT(corner >= -1 && corner < fine.size, "invalid corner index", debug);
            if (corner != -1 && s > min_steps && (flags[corner] & kOnScalp)) return;
        }
    }

    // Tip-to-root candidate from surface cell i: grown both ways from the cell
    // centre, backward part reversed in front of the forward part.
    void trace_both_ways(int i, int max_steps, std::vector<float3>& points,
                         std::vector<int>& indices, std::vector<float3>& fwd,
                         std::vector<int>& fwd_indices, std::vector<float3>& bwd,
                         std::vector<int>& bwd_indices) const {
        const int3 seed = morton_decode(surface[i]);
        const float3 seed_pos = fine.cell_center(seed);
        fwd.push_back(seed_pos);
        fwd_indices.push_back(i);
        float3 dir = normalize(make_float3(1.f, 1.f, 1.f));
        const StructureTensor t = fine.interpolate(seed, seed_pos);
        if (t.trace() < 1e-4f) return;
        fine.main_direction(t, dir);
        grow(seed, seed_pos, dir, true, max_steps, fwd, fwd_indices);
        grow(seed, seed_pos, dir, false, max_steps, bwd, bwd_indices);
        for (size_t j = 0; j < bwd.size(); ++j) {
            points.push_back(bwd[bwd.size() - j - 1]);
            indices.push_back(bwd_indices[bwd_indices.size() - j - 1]);
        }
        for (size_t j = 0; j < fwd.size(); ++j) {
            points.push_back(fwd[j]);
            indices.push_back(fwd_indices[j]);
        }
    }

    // Root-to-tip candidate from scalp corner i, grown from the centre of the
    // cell whose lower corner it is, away from the scalp.
    void trace_from_root(int i, int max_steps, std::vector<float3>& points,
                         std::vector<int>& indices) const {
        const int3 seed = morton_decode(fine.codes[i]);
        const float3 seed_pos = fine.cell_center(seed);
        points.push_back(seed_pos);
        // surface-cell index of the seed cell
        indices.push_back(find_surface(seed));
        const float3 normal = make_float3(normals[3 * i], normals[3 * i + 1], normals[3 * i + 2]);
        STITCH_ASSERT(norm(normal) > 1e-3f, "zero scalp normal", debug);
        float3 dir = normalize(make_float3(1.f, 1.f, 1.f));
        const StructureTensor t = fine.interpolate(seed, seed_pos);
        if (t.trace() < 1e-4f) return;
        fine.main_direction(t, dir);
        const bool forward = !(dot(dir, normal) < 0);
        grow(seed, seed_pos, dir, forward, max_steps, points, indices,
             params::min_steps_before_scalp);
    }

    bool on_scalp(const float3& p) const {
        const int i = fine.find(fine.cell_of(p));
        STITCH_ASSERT(i >= -1 && i < fine.size, "invalid corner index", debug);
        return i != -1 && (flags[i] & kOnScalp);
    }

    // Orients the strand root first. Loops (both ends on the scalp) are
    // reported without orienting them; they are discarded.
    StrandType resolve_root(std::vector<float3>& points, std::vector<int>& indices) const {
        if (points.size() < 2) return StrandType::kInvalid;
        const bool start = on_scalp(points.front());
        const bool end = on_scalp(points.back());
        if (start && end) return StrandType::kLoop;
        if (start) return StrandType::kSingleRoot;
        if (end) {
            std::reverse(points.begin(), points.end());
            std::reverse(indices.begin(), indices.end());
            return StrandType::kSingleRoot;
        }
        return StrandType::kStray;
    }

    // Unit direction of segment (i, i+1); i = -1 or the last index means the
    // last segment.
    static float3 tangent(const std::vector<float3>& points, int i) {
        const int n = (int)points.size();
        if (n < 2) return make_float3(0.0f, 0.0f, 0.0f);
        int i0 = i, i1 = i + 1;
        if (i == -1 || i == n - 1) {
            i0 = n - 2;
            i1 = n - 1;
        }
        return normalize(sub(points[i1], points[i0]));
    }

    // Cuts the tip after a kink of more than 35 degrees within the last 10
    // vertices, if the field at the tip is thin.
    void prune_tip(std::vector<float3>& points, std::vector<int>& indices) const {
        const int n = (int)points.size();
        if (n <= params::max_tip_vertices) return;
        const float cos_threshold = cosf(params::max_tip_deviation_degree * (kPi / 180.0f));
        int prune_index = n - 1;
        float3 tip_tangent{};
        StructureTensor tip;
        for (int i = n - 1; i > n - params::max_tip_vertices; --i) {
            if (i == n - 1) {
                tip_tangent = tangent(points, i);
                tip = fine.interpolate(fine.cell_of(points[i]), points[i]);
            }
            const float alignment = dot(tip_tangent, tangent(points, i - 1));
            if (alignment < cos_threshold && tip.trace() < 0.5f) {
                prune_index = i - 1;
                break;
            }
        }
        if (prune_index < n - 1) {
            points.erase(points.begin() + prune_index, points.end());
            indices.erase(indices.begin() + prune_index, indices.end());
        }
    }

    bool inside_head(const float3& p) const {
        const int3 cell = fine.cell_of(p);
        for (int dz = 0; dz <= 1; ++dz) {
            for (int dy = 0; dy <= 1; ++dy) {
                for (int dx = 0; dx <= 1; ++dx) {
                    const int i = fine.find(offset(cell, dx, dy, dz));
                    STITCH_ASSERT(i >= -1 && i < fine.size, "invalid corner index", debug);
                    if (i != -1 && (flags[i] & kInsideHead)) return true;
                }
            }
        }
        return false;
    }

    // Drops the vertices before the last one inside the head if that vertex is
    // on the scalp; otherwise (tunnelling through the head) drops the strand.
    void trim_inside_head(std::vector<float3>& points, std::vector<int>& indices) const {
        int last_inside = -1;
        for (int i = 0; i < (int)points.size(); ++i) {
            if (inside_head(points[i])) last_inside = i;
        }
        if (last_inside == -1) return;
        // the indices are trimmed with the points, so that the removed vertices take
        // no part in the overlap test and the marking of covered cells
        if (on_scalp(points[last_inside])) {
            if (last_inside > 0) {
                points.erase(points.begin(), points.begin() + last_inside);
                indices.erase(indices.begin(), indices.begin() + last_inside);
            }
        } else {
            points.clear();
            indices.clear();
        }
    }

    // Agreement with the disambiguated coarse field: too many confident
    // opposing corners, or a negative confidence-weighted alignment, fail.
    // Strands without any confidence weight pass.
    bool directions_valid(const std::vector<float3>& points) const {
        int violations = 0;
        float alignment = 0.0f;
        float weight = 0.0f;
        for (int v = 1; v < (int)points.size(); ++v) {
            const float3 seg = normalize(sub(points[v], points[v - 1]));
            const int3 cell = cell_of(points[v], fine.center, fine.scale, coarse_level);
            for (int dz = 0; dz <= 1; ++dz) {
                for (int dy = 0; dy <= 1; ++dy) {
                    for (int dx = 0; dx <= 1; ++dx) {
                        const int i = find_index(offset(cell, dx, dy, dz), coarse, n_coarse);
                        STITCH_ASSERT(i >= -1 && i < n_coarse, "invalid coarse index", debug);
                        if (i == -1) continue;
                        const float3 dir = {field[3 * i], field[3 * i + 1], field[3 * i + 2]};
                        if (norm(dir) < 1e-3f) continue;
                        const float c = confidences[i];
                        const float d = dot(seg, dir);
                        if (c > params::confidence_threshold && d < -0.85) {
                            if (++violations >= params::max_violations) return false;
                        }
                        alignment += d * c;
                        weight += c;
                    }
                }
            }
        }
        if (weight > 1.e-4f && alignment / weight < params::invalid_score_threshold) return false;
        return true;
    }

    static float length(const std::vector<float3>& points, float step) {
        return points.empty() ? 0.f : static_cast<float>(points.size() - 1) * step;
    }

    bool mostly_covered(const std::vector<int>& indices) const {
        int count = 0;
        for (const int i : indices) {
            if (i >= 0 && i < n_surface && (covered[i] & kCovered)) count++;
        }
        return (float)count / (float)indices.size() > params::max_overlap_ratio;
    }

    // Marks the strand's surface cells and their 26 neighbours as covered.
    void cover(const std::vector<int>& indices) const {
        for (const int i : indices) {
            if (i < 0 || i >= n_surface) continue;
            const int3 cell = morton_decode(surface[i]);
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int j = find_surface(offset(cell, dx, dy, dz));
                        STITCH_ASSERT(j >= -1 && j < n_surface, "invalid surface index", debug);
                        if (j != -1) covered[j] |= kCovered;
                    }
                }
            }
        }
    }

    // Pruning, trimming and checks shared by both passes; true if the
    // candidate may be committed.
    bool finish(std::vector<float3>& points, std::vector<int>& indices) const {
        if (resolve_root(points, indices) != StrandType::kSingleRoot) return false;
        prune_tip(points, indices);
        trim_inside_head(points, indices);
        if (check_directions && !directions_valid(points)) return false;
        return !(length(points, step) < params::min_strand_length);
    }

    // Marks the scalp corners within one follicle spacing of corner i.
    void mark_near_root(int i) const {
        const float3 seed_pos = fine.cell_center(morton_decode(fine.codes[i]));
        const float r = params::follicle_spacing;
        const int3 lo = fine.cell_of(make_float3(seed_pos.x - r, seed_pos.y - r, seed_pos.z - r));
        const int3 hi = fine.cell_of(make_float3(seed_pos.x + r, seed_pos.y + r, seed_pos.z + r));
        for (int gz = lo.z; gz <= hi.z; ++gz) {
            for (int gy = lo.y; gy <= hi.y; ++gy) {
                for (int gx = lo.x; gx <= hi.x; ++gx) {
                    const int3 idx = make_int3(gx, gy, gz);
                    if (norm(sub(fine.cell_center(idx), seed_pos)) > r) continue;
                    const int j = fine.find(idx);
                    STITCH_ASSERT(j >= -1 && j < fine.size, "invalid corner index", debug);
                    if (j != -1) flags[j] |= kNearRoot;
                }
            }
        }
    }
};

struct Progress {
    const char* label;
    int total;
    bool enabled;
    int done = 0;

    void step() {
        if (!enabled) return;
        int count;
#pragma omp atomic capture
        count = ++done;
        if (count % 10000 == 0 || count == total) {
#pragma omp critical(stitch_progress)
            {
                std::printf("\r%s %d / %d (%.2f%%)", label, count, total, 100.f * count / total);
                if (count == total) std::printf("\n");
                std::fflush(stdout);
            }
        }
    }
};

void trace_tip_to_root(const Tracer& tr, int max_steps, int threads, bool verbose,
                       std::vector<std::vector<float3>>& strands) {
    Progress progress{"tip to root:", tr.n_surface, verbose};
#pragma omp parallel num_threads(threads)
    {
        std::vector<float3> points, fwd, bwd;
        std::vector<int> indices, fwd_indices, bwd_indices;
        points.reserve(2 * max_steps);
        indices.reserve(2 * max_steps);
        fwd.reserve(max_steps);
        fwd_indices.reserve(max_steps);
        bwd.reserve(max_steps);
        bwd_indices.reserve(max_steps);

#pragma omp for schedule(dynamic)
        for (int i = 0; i < tr.n_surface; ++i) {
            if (!(tr.covered[i] & kCovered)) {
                points.clear();
                indices.clear();
                fwd.clear();
                fwd_indices.clear();
                bwd.clear();
                bwd_indices.clear();
                tr.trace_both_ways(i, max_steps, points, indices, fwd, fwd_indices, bwd,
                                   bwd_indices);
                STITCH_ASSERT(points.size() == indices.size(), "points and indices differ",
                              tr.debug);
                // the seed itself stays in `fwd` when the seed cell is empty
                const bool traced = indices.size() == fwd_indices.size() + bwd_indices.size();
                if (traced && points.size() >= 2 && tr.finish(points, indices)) {
#pragma omp critical(stitch_commit)
                    {
                        if (!tr.mostly_covered(indices)) {
                            tr.cover(indices);
                            strands.push_back(points);
                        }
                    }
                }
            }
            progress.step();
        }
    }
}

void trace_root_to_tip(const Tracer& tr, int max_steps, bool verbose,
                       std::vector<std::vector<float3>>& strands) {
    Progress progress{"root to tip:", tr.fine.size, verbose};
    std::vector<float3> points;
    std::vector<int> indices;
    for (int i = 0; i < tr.fine.size; ++i) {
        if ((tr.flags[i] & kOnScalp) && !(tr.flags[i] & kNearRoot)) {
            tr.flags[i] |= kNearRoot | kRoot;
            tr.mark_near_root(i);
            points.clear();
            indices.clear();
            tr.trace_from_root(i, max_steps, points, indices);
            STITCH_ASSERT(points.size() == indices.size(), "points and indices differ", tr.debug);
            if (points.size() >= 2 && tr.finish(points, indices) && !tr.mostly_covered(indices)) {
                tr.cover(indices);
                strands.push_back(points);
            }
        }
        progress.step();
    }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> trace_strands(
    const torch::Tensor& corner_codes, const torch::Tensor& corner_flags,
    const torch::Tensor& corner_normals, const torch::Tensor& s_grid,
    const torch::Tensor& surface_codes, const torch::Tensor& coarse_field,
    const torch::Tensor& coarse_confidences, const torch::Tensor& coarse_codes,
    const torch::Tensor& grid_center, double grid_scale, int64_t level, int64_t coarse_level,
    int64_t max_steps, double step_size, bool check_directions, int64_t power_iterations,
    int64_t num_threads, bool verbose, bool debug) {
    for (const auto* t : {&corner_codes, &surface_codes, &coarse_codes}) {
        STITCH_CHECK_CPU(*t);
        STITCH_CHECK_DTYPE(*t, torch::kInt64);
    }
    for (const auto* t : {&corner_normals, &s_grid, &coarse_field, &coarse_confidences,
                          &grid_center}) {
        STITCH_CHECK_CPU(*t);
        STITCH_CHECK_DTYPE(*t, torch::kFloat32);
    }
    STITCH_CHECK_CPU(corner_flags);
    STITCH_CHECK_DTYPE(corner_flags, torch::kUInt8);
    const int64_t n = corner_codes.numel();
    TORCH_CHECK(n < INT32_MAX && surface_codes.numel() < INT32_MAX, "too many corners");
    TORCH_CHECK(corner_flags.numel() == n, "corner_flags must have one entry per corner");
    TORCH_CHECK(corner_normals.numel() == 3 * n, "corner_normals must have shape [N, 3]");
    TORCH_CHECK(s_grid.numel() == 6 * n, "s_grid must have shape [N, 6]");
    TORCH_CHECK(coarse_field.numel() == 3 * coarse_codes.numel() &&
                    coarse_confidences.numel() == coarse_codes.numel(),
                "coarse_field / coarse_confidences must match coarse_codes");
    TORCH_CHECK(grid_center.numel() == 3, "grid_center must have 3 elements");

    const torch::Tensor codes = corner_codes.contiguous();
    torch::Tensor flags = corner_flags.contiguous().clone();  // the tracer marks roots
    const torch::Tensor normals = corner_normals.contiguous();
    const torch::Tensor s = s_grid.contiguous();
    const torch::Tensor surf = surface_codes.contiguous();
    const torch::Tensor cfield = coarse_field.contiguous();
    const torch::Tensor cconf = coarse_confidences.contiguous();
    const torch::Tensor ccodes = coarse_codes.contiguous();
    const torch::Tensor center = grid_center.contiguous();
    torch::Tensor covered = torch::zeros({surface_codes.numel()}, torch::kUInt8);

    const Tracer tracer{
        TensorGrid{reinterpret_cast<const uint64_t*>(codes.data_ptr<int64_t>()),
                   static_cast<int>(n), s.data_ptr<float>(), center.data_ptr<float>(),
                   static_cast<float>(grid_scale), static_cast<int>(level),
                   static_cast<int>(power_iterations), debug},
        flags.data_ptr<uint8_t>(),
        normals.data_ptr<float>(),
        reinterpret_cast<const uint64_t*>(surf.data_ptr<int64_t>()),
        static_cast<int>(surf.numel()),
        covered.data_ptr<uint8_t>(),
        reinterpret_cast<const uint64_t*>(ccodes.data_ptr<int64_t>()),
        static_cast<int>(ccodes.numel()),
        cfield.data_ptr<float>(),
        cconf.data_ptr<float>(),
        static_cast<int>(coarse_level),
        static_cast<float>(step_size),
        check_directions,
        debug};
    const int threads = num_threads > 0 ? static_cast<int>(num_threads) : omp_get_max_threads();

    std::vector<std::vector<float3>> tip_to_root, root_to_tip;
    trace_tip_to_root(tracer, static_cast<int>(max_steps), threads, verbose, tip_to_root);
    trace_root_to_tip(tracer, static_cast<int>(2 * max_steps), verbose, root_to_tip);

    int64_t n_points = 0;
    for (const auto* set : {&root_to_tip, &tip_to_root}) {
        for (const auto& strand : *set) n_points += static_cast<int64_t>(strand.size());
    }
    const int64_t n_strands = static_cast<int64_t>(root_to_tip.size() + tip_to_root.size());
    torch::Tensor points = torch::empty({n_points, 3}, torch::kFloat32);
    torch::Tensor counts = torch::empty({n_strands}, torch::kInt32);
    float* p = points.data_ptr<float>();
    int* c = counts.data_ptr<int>();
    int64_t k = 0, j = 0;
    for (const auto* set : {&root_to_tip, &tip_to_root}) {
        for (const auto& strand : *set) {
            for (const float3& v : strand) {
                p[3 * k] = v.x;
                p[3 * k + 1] = v.y;
                p[3 * k + 2] = v.z;
                ++k;
            }
            c[j++] = static_cast<int>(strand.size());
        }
    }
    return {points, counts};
}

int64_t openmp_max_threads() { return omp_get_max_threads(); }

}  // namespace stitch
