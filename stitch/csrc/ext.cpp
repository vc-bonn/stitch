// SPDX-License-Identifier: MIT
//
// Python bindings of the extension stitch._C (see stitch/ops.py).

#include <torch/extension.h>

#include "ops.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Grid, direction disambiguation and strand tracing operations of STITCH";
    m.def("surfel_cells", &stitch::surfel_cells);
    m.def("splat_surfels", &stitch::splat_surfels);
    m.def("interpolate_coarse_to_fine", &stitch::interpolate_coarse_to_fine);
    // the OpenMP functions release the GIL while they run
    m.def("resolve_directions", &stitch::resolve_directions,
          pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("invalid_direction_strands", &stitch::invalid_direction_strands,
          pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("trace_strands", &stitch::trace_strands,
          pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("openmp_max_threads", &stitch::openmp_max_threads);
}
