// SPDX-License-Identifier: MIT
//
// Checks shared by the CUDA kernels and the OpenMP code.
//
// Input checks (device, dtype, shape) are always on. The assertions inside the
// algorithms run only with `debug`, as do the device synchronisations after
// each kernel; they report a failure by throwing std::runtime_error.

#pragma once

#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <iostream>
#include <stdexcept>

#define STITCH_CHECK_CPU(x) TORCH_CHECK((x).device().is_cpu(), #x " must be a CPU tensor")
#define STITCH_CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define STITCH_CHECK_DTYPE(x, dtype) \
    TORCH_CHECK((x).scalar_type() == (dtype), #x " must have dtype " #dtype)

// Assertion inside an algorithm; checked only with `debug`.
#define STITCH_ASSERT(cond, msg, debug)                                                     \
    do {                                                                                    \
        if ((debug) && !(cond)) {                                                           \
            std::cerr << "[stitch] assertion failed at " << __FILE__ << ":" << __LINE__     \
                      << ": " #cond "\n  " << (msg) << std::endl;                          \
            throw std::runtime_error(msg);                                                  \
        }                                                                                   \
    } while (0)

// After a kernel launch: launch errors are always checked; with `debug` the
// device is synchronised so that errors inside the kernel surface here.
#define STITCH_KERNEL_CHECK(debug)                                                          \
    do {                                                                                    \
        C10_CUDA_KERNEL_LAUNCH_CHECK();                                                     \
        if (debug) {                                                                        \
            const cudaError_t err = cudaDeviceSynchronize();                                \
            TORCH_CHECK(err == cudaSuccess, "CUDA error after kernel at ", __FILE__, ":",   \
                        __LINE__, ": ", cudaGetErrorString(err));                           \
        }                                                                                   \
    } while (0)
