/*
 * Copyright (c) 2026 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef FLASHINFER_MAMBA_LAUNCH_CHECKPOINTING_SSU_ROWS_CUH_
#define FLASHINFER_MAMBA_LAUNCH_CHECKPOINTING_SSU_ROWS_CUH_

// Like launch_checkpointing_ssu.cuh, this header needs the JIT config constants (DIM, DSTATE,
// NPREDICTED, MAX_WINDOW, HEADS_PER_GROUP, NGROUPS, ENABLE_PDL) defined before it is included.

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <type_traits>

#include "../utils.cuh"
#include "checkpointing_ssu_rows.cuh"
#include "kernel_checkpointing_ssu_rows.cuh"

namespace flashinfer::mamba::checkpointing {

namespace rows {

template <typename T>
inline constexpr bool is_scalar_dtype = std::is_same_v<T, float> || is_bf16<T>;

// Resident CTAs per SM the main kernel is compiled for (64 registers per thread at 128 threads).
constexpr int kMainMinBlocks = 8;

constexpr bool kDstateFits = DSTATE == 64 || DSTATE == 128 || DSTATE == 256;
// Owner groups per block (1 where the geometry does not exist, so nothing below divides by 0).
constexpr int kOwners = kDstateFits ? kWarps * (32 / (DSTATE / kColsPerLane)) : 1;

template <int PREFETCH_ROWS>
inline constexpr bool prefetch_fits =
    kDstateFits && (DIM % kOwners == 0) && ((DIM / kOwners) % PREFETCH_ROWS == 0);

inline int num_sms() {
  static int const n = [] {
    int dev = 0, count = 0;
    FLASHINFER_CUDA_CHECK(cudaGetDevice(&dev));
    FLASHINFER_CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev));
    return count;
  }();
  return n;
}

// A launch knob: the argument when positive, else the environment variable, else 0.
inline int knob(int value, char const* env) {
  if (value > 0) return value;
  char const* e = std::getenv(env);
  return e ? std::atoi(e) : 0;
}

// What the main kernel asks of the state and the rings. Returns whether the state can be read
// 32 bytes at a time.
inline bool check_state_and_rings(CheckpointingSsuParams const& params) {
  FLASHINFER_CHECK(params.nheads / params.ngroups == HEADS_PER_GROUP,
                   "nheads/ngroups (=", params.nheads / params.ngroups,
                   ") must match JIT HEADS_PER_GROUP=", HEADS_PER_GROUP);
  FLASHINFER_CHECK(params.ngroups == NGROUPS, "ngroups (=", params.ngroups,
                   ") must match JIT NGROUPS=", NGROUPS);
  // The state is read and written 32 bytes at a time when its base allows it (16 otherwise),
  // the ring's B rows 16 bytes at a time, its x rows up to four values (8 bytes) at a time;
  // every such access starts a whole number of those units from the tensor base.
  FLASHINFER_CHECK_ALIGNMENT(params.state, 16);
  FLASHINFER_CHECK_ALIGNMENT(params.B_cache, 16);
  FLASHINFER_CHECK_ALIGNMENT(params.x_cache, 8);
  FLASHINFER_CHECK(params.state_stride_seq % 8 == 0 && params.B_cache_stride_seq % 8 == 0 &&
                       params.B_cache_stride_group % 8 == 0 && params.B_cache_stride_pos % 8 == 0,
                   "state and B_cache strides must be multiples of 8 elements");
  FLASHINFER_CHECK(params.x_cache_stride_seq % 4 == 0 && params.x_cache_stride_head % 4 == 0 &&
                       params.x_cache_stride_pos % 4 == 0,
                   "x_cache strides must be multiples of 4 elements");
  return reinterpret_cast<uintptr_t>(params.state) % 32 == 0;
}

}  // namespace rows

template <typename input_t, typename dt_t, typename weight_t, typename matrixA_t, typename state_t,
          typename stateIndex_t>
void launchCheckpointingSsuRows(CheckpointingSsuParams& params, int ctas_per_sm, int prefetch_rows,
                                cudaStream_t stream) {
  constexpr bool supported =
      std::is_same_v<state_t, float> && rows::is_bf16<input_t> && rows::is_scalar_dtype<dt_t> &&
      rows::is_scalar_dtype<weight_t> && rows::is_scalar_dtype<matrixA_t> && NPREDICTED == 1 &&
      rows::kDstateFits && MAX_WINDOW <= DSTATE / 8 && MAX_WINDOW <= 16 && rows::prefetch_fits<1>;
  if constexpr (!supported) {
    FLASHINFER_CHECK(false,
                     "rows checkpointing SSU needs float32 state, bfloat16 activations, float32 or "
                     "bfloat16 dt/A/D/dt_bias, one token per step, dstate in {64, 128, 256}, "
                     "max_window <= min(dstate / 8, 16) and dim divisible by 256 / dstate * 4");
  } else {
    FLASHINFER_CHECK(params.rows_scratch != nullptr, "rows checkpointing SSU needs its scratch");
    FLASHINFER_CHECK(params.cu_seqlens == nullptr, "rows checkpointing SSU has no varlen mode");
    bool const wide_state = rows::check_state_and_rings(params);
    // The new token's B and C are read 16 bytes at a time, like the ring's.
    FLASHINFER_CHECK_ALIGNMENT(params.B, 16);
    FLASHINFER_CHECK_ALIGNMENT(params.C, 16);
    FLASHINFER_CHECK(params.B_stride_seq % 8 == 0 && params.C_stride_seq % 8 == 0,
                     "B and C strides must be multiples of 8 elements");

    // Precompute: one CTA per (row, group). It starts when every kernel before it has ended,
    // also in a module stamped with ENABLE_PDL: the main's blocks read state ahead of their
    // wait, so nothing before the precompute may still be running.
    {
      cudaLaunchAttribute attrs[1];
      attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attrs[0].val.programmaticStreamSerializationAllowed = 0;
      cudaLaunchConfig_t cfg;
      cfg.gridDim = dim3(params.batch, params.ngroups);
      cfg.blockDim = dim3(rows::kPrecomputeThreads);
      cfg.dynamicSmemBytes = 0;
      cfg.stream = stream;
      cfg.attrs = attrs;
      cfg.numAttrs = 1;
      auto launch = [&](auto softplus_tag) {
        auto func = rows::checkpointing_ssu_rows_precompute_kernel<
            input_t, dt_t, weight_t, matrixA_t, stateIndex_t, MAX_WINDOW, DIM, DSTATE,
            HEADS_PER_GROUP, decltype(softplus_tag)::value>;
        FLASHINFER_CUDA_CHECK(cudaLaunchKernelEx(&cfg, func, params));
      };
      if (params.dt_softplus) {
        launch(std::true_type{});
      } else {
        launch(std::false_type{});
      }
    }

    // Main: persistent blocks, block b on unit b first, then on units claimed from a counter in
    // the scratch, so the grid is just the resident set: at most the blocks per SM the kernel is
    // compiled for, since a block beyond them would hold its own unit until it gets an SM.
    int64_t const total_work = static_cast<int64_t>(params.batch) * params.nheads;
    int cps = rows::knob(ctas_per_sm, "FLASHINFER_SSU_ROWS_CTA_PER_SM");
    if (cps <= 0 || cps > rows::kMainMinBlocks) cps = rows::kMainMinBlocks;
    int64_t const resident = static_cast<int64_t>(cps) * rows::num_sms();
    int64_t const grid = total_work < resident ? total_work : resident;

    // State rows in flight per lane: the deepest setting the shape allows. With the z gate
    // the deepest one spills registers, so the default stops at 2 there.
    int prefetch = rows::knob(prefetch_rows, "FLASHINFER_SSU_ROWS_PREFETCH");
    if (prefetch <= 0) {
      prefetch =
          (rows::prefetch_fits<4> && params.z == nullptr) ? 4 : (rows::prefetch_fits<2> ? 2 : 1);
    }
    FLASHINFER_CHECK(prefetch == 1 || prefetch == 2 || prefetch == 4,
                     "rows prefetch depth must be 1, 2 or 4, got ", prefetch);

    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;  // co-launch with the precompute
    cudaLaunchConfig_t cfg;
    cfg.gridDim = dim3(static_cast<unsigned>(grid));
    cfg.blockDim = dim3(rows::kThreads);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;
    auto launch = [&](auto prefetch_tag, auto z_tag, auto wide_tag) {
      constexpr int PREFETCH = decltype(prefetch_tag)::value;
      if constexpr (rows::prefetch_fits<PREFETCH>) {
        auto func = rows::checkpointing_ssu_rows_main_kernel<
            input_t, stateIndex_t, MAX_WINDOW, DIM, DSTATE, HEADS_PER_GROUP, NGROUPS, PREFETCH,
            rows::kMainMinBlocks, decltype(wide_tag)::value, decltype(z_tag)::value, ENABLE_PDL>;
        FLASHINFER_CUDA_CHECK(cudaLaunchKernelEx(&cfg, func, params));
      } else {
        FLASHINFER_CHECK(false, "rows prefetch depth ", PREFETCH, " does not divide dim / ",
                         rows::kOwners);
      }
    };
    auto launch_prefetch = [&](auto z_tag, auto wide_tag) {
      if (prefetch == 4) {
        launch(std::integral_constant<int, 4>{}, z_tag, wide_tag);
      } else if (prefetch == 2) {
        launch(std::integral_constant<int, 2>{}, z_tag, wide_tag);
      } else {
        launch(std::integral_constant<int, 1>{}, z_tag, wide_tag);
      }
    };
    auto launch_z = [&](auto wide_tag) {
      if (params.z != nullptr) {
        launch_prefetch(std::true_type{}, wide_tag);
      } else {
        launch_prefetch(std::false_type{}, wide_tag);
      }
    };
    if (wide_state) {
      launch_z(std::true_type{});
    } else {
      launch_z(std::false_type{});
    }
  }
}

}  // namespace flashinfer::mamba::checkpointing

#endif  // FLASHINFER_MAMBA_LAUNCH_CHECKPOINTING_SSU_ROWS_CUH_
