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
#ifndef FLASHINFER_MAMBA_KERNEL_CHECKPOINTING_SSU_ROWS_CUH_
#define FLASHINFER_MAMBA_KERNEL_CHECKPOINTING_SSU_ROWS_CUH_

// "Rows" checkpointing SSU: fp32 state, one new token per step, fp32 arithmetic throughout.
//
// The tensor-core checkpointing kernels narrow an fp32 state to bf16 for the readout and round
// the scaled fold operand and the C.B coefficients to bf16. This pair does neither: every
// product that reaches the state or the output is an fp32 multiply-add on exactly widened
// operands. It also streams the state straight into registers (the layout of the eager
// headdim-64 fp32 row kernel: 16 lanes own a row, 8 columns each, 256-bit loads), so a
// no-write step is a read-only pass over the checkpoint with no shared memory.
//
//   precompute  grid (batch, ngroups), one warp per CTA: C.B for the new token and for the
//               ring, dt processing, decays; writes kScratchFloats floats per (row, head) and
//               appends B and dt to the ring. All transcendental math is here.
//   main        persistent blocks over (row, head) units, a block's own first, then claimed
//               ones: readout from checkpoint + ring; on a write step folds the ring into the
//               state first and stores it. Appends x.
//
// Ring contract, host bookkeeping and tensor layouts are those of checkpointing_ssu.cuh.
//
// The file is plain CUDA C++ (no CuTe) so that the same source also builds against the CPU
// emulation shim used to check its control flow and arithmetic without a GPU.

#include <cstdint>
#include <type_traits>

#include "checkpointing_ssu.cuh"

#if !defined(FLASHINFER_SSU_ROWS_EMULATION)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace flashinfer::mamba::checkpointing::rows {

// Scratch written by the precompute and read by the main, per (row, head), fp32.
//   [0, MAX_WINDOW)  ring coefficient of entry k: no-write step (C.B_k) * exp(A * (dt of every
//                    later token, the new one included)) * dt_k; write step exp(A * (dt of the
//                    later ring tokens)) * dt_k.
//   [16]             decay applied to the checkpoint readout
//   [17]             dt_new * (C.B_new) + D
//   [18]             decay applied to the checkpoint before the fold (write step)
constexpr int kScratchFloats = 32;
constexpr int kScratchDecayReadout = 16;
constexpr int kScratchCbD = 17;
constexpr int kScratchDecayFold = 18;
// In the first (row, head) entry only: the main kernel's work counter, zeroed by the precompute.
constexpr int kScratchWorkCounter = 31;
constexpr int kThreads = 128;
constexpr int kWarps = 4;
constexpr int kColsPerLane = 8;
// The precompute runs one warp per CTA: its C.B dot products are per (row, group), and one
// warp per CTA lets the whole grid be resident at once.
constexpr int kPrecomputeThreads = 32;
// Ring rows an owner group of the precompute holds at once: the power of two that covers its
// `slots` entries, 8 at most (32 registers of packed B per lane).
constexpr int ring_rows_per_pass(int slots) {
  int rows = 1;
  while (rows < slots && rows < 8) rows *= 2;
  return rows;
}

template <typename T>
inline constexpr bool is_bf16 = std::is_same_v<T, __nv_bfloat16>;

__device__ __forceinline__ float bf16_bits_to_f32(uint32_t bits) {
  return __uint_as_float(bits << 16);
}

// One per-head scalar (A, D, dt_bias, dt) in its native dtype.
template <typename T>
__device__ __forceinline__ float load_scalar(void const* base, int64_t index) {
  if constexpr (std::is_same_v<T, float>) {
    return reinterpret_cast<float const*>(base)[index];
  } else {
    static_assert(is_bf16<T>, "rows checkpointing SSU reads float32 or bfloat16 scalars");
    return bf16_bits_to_f32(reinterpret_cast<uint16_t const*>(base)[index]);
  }
}

// Eight consecutive bf16 values (16 bytes, 16-byte aligned) widened exactly.
__device__ __forceinline__ void load_bf16x8(void const* base, int64_t index, float (&out)[8]) {
  uint32_t const* __restrict__ words =
      reinterpret_cast<uint32_t const*>(reinterpret_cast<uint16_t const*>(base) + index);
#if defined(FLASHINFER_SSU_ROWS_EMULATION)
  uint32_t w[4] = {words[0], words[1], words[2], words[3]};
#else
  uint4 const v = *reinterpret_cast<uint4 const*>(words);
  uint32_t w[4] = {v.x, v.y, v.z, v.w};
#endif
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[2 * i] = __uint_as_float(w[i] << 16);
    out[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}

// 256-bit global loads and stores need sm_100+ and PTX ISA 8.8 (CUDA 12.9).
#if !defined(FLASHINFER_SSU_ROWS_EMULATION) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    defined(__CUDACC_VER_MAJOR__) &&                                                              \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
#define FLASHINFER_SSU_ROWS_HAVE_V8 1
#else
#define FLASHINFER_SSU_ROWS_HAVE_V8 0
#endif

// Eight consecutive fp32 state values of one row. WIDE: one 256-bit access (the address must
// be 32-byte aligned); otherwise two 128-bit accesses (16-byte aligned).
template <bool WIDE>
__device__ __forceinline__ void load_state8(float const* p, float (&out)[8]) {
#if defined(FLASHINFER_SSU_ROWS_EMULATION)
  for (int i = 0; i < 8; ++i) out[i] = p[i];
#else
#if FLASHINFER_SSU_ROWS_HAVE_V8
  if constexpr (WIDE) {
    unsigned r0, r1, r2, r3, r4, r5, r6, r7;
    asm volatile("ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
                 : "l"((void const*)p)
                 : "memory");
    out[0] = __uint_as_float(r0);
    out[1] = __uint_as_float(r1);
    out[2] = __uint_as_float(r2);
    out[3] = __uint_as_float(r3);
    out[4] = __uint_as_float(r4);
    out[5] = __uint_as_float(r5);
    out[6] = __uint_as_float(r6);
    out[7] = __uint_as_float(r7);
    return;
  }
#endif
  float4 const lo = reinterpret_cast<float4 const*>(p)[0];
  float4 const hi = reinterpret_cast<float4 const*>(p)[1];
  out[0] = lo.x;
  out[1] = lo.y;
  out[2] = lo.z;
  out[3] = lo.w;
  out[4] = hi.x;
  out[5] = hi.y;
  out[6] = hi.z;
  out[7] = hi.w;
#endif
}

template <bool WIDE>
__device__ __forceinline__ void store_state8(float* p, float const (&in)[8]) {
#if defined(FLASHINFER_SSU_ROWS_EMULATION)
  for (int i = 0; i < 8; ++i) p[i] = in[i];
#else
#if FLASHINFER_SSU_ROWS_HAVE_V8
  if constexpr (WIDE) {
    asm volatile("st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" ::"l"((void*)p),
                 "r"(__float_as_uint(in[0])), "r"(__float_as_uint(in[1])),
                 "r"(__float_as_uint(in[2])), "r"(__float_as_uint(in[3])),
                 "r"(__float_as_uint(in[4])), "r"(__float_as_uint(in[5])),
                 "r"(__float_as_uint(in[6])), "r"(__float_as_uint(in[7]))
                 : "memory");
    return;
  }
#endif
  reinterpret_cast<float4*>(p)[0] = make_float4(in[0], in[1], in[2], in[3]);
  reinterpret_cast<float4*>(p)[1] = make_float4(in[4], in[5], in[6], in[7]);
#endif
}

// Sum over the lanes that own one row. LANES_PER_ROW is a power of two, so the xor partners
// stay inside the owner group.
template <int LANES_PER_ROW>
__device__ __forceinline__ float reduce_row(float v) {
#pragma unroll
  for (int off = LANES_PER_ROW / 2; off >= 1; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

// The readout's ring term with its rounding spelled out, so that every instantiation (and the
// CPU emulation) evaluates it the same way: one rounded product, then one fused multiply-add.
__device__ __forceinline__ float rows_mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float rows_fma(float a, float b, float c) { return __fmaf_rn(a, b, c); }

// Ask for the cache line at p without waiting for it (ties up no register). The ring rows a
// kernel is about to walk one after another are requested this way, all at once, so the walk
// does not pay one cold miss per row in series.
__device__ __forceinline__ void prefetch_line(void const* p) {
#if defined(FLASHINFER_SSU_ROWS_EMULATION)
  (void)p;
#else
  asm volatile("prefetch.global.L1 [%0];" ::"l"(p) : "memory");
#endif
}
constexpr int kLineElems16 = 32;  // bf16 values per 64-byte line

// Whether a slot's ring is folded this step. Always when it is full; and, when the caller hands
// a mask (one int32 per slot), also when the slot's entry is non-zero and the ring holds
// something: an early fold, by which a caller spreads the folds of its slots over the steps.
// The host's tracker follows the same rule. One expression on purpose: with an early return the
// flag is carried in a general register instead of a predicate, which the main kernel has to
// spill at PREFETCH_ROWS = 4.
template <int MAX_WINDOW>
__device__ __forceinline__ bool fold_due(void const* fold_mask, int64_t slot, int prev_k) {
  return prev_k + 1 > MAX_WINDOW || (fold_mask != nullptr && prev_k >= 1 &&
                                     reinterpret_cast<int32_t const*>(fold_mask)[slot] != 0);
}

// A slot's entry of ring_start / prev_num_accepted. Either may be a strided 1-D view (a per-slot
// field of a larger cache page) whose stride the host has checked to fit in int32. The offset is
// formed as tracker_offset() of kernel_checkpointing_ssu_common.cuh forms it: 32-bit operands,
// 64-bit product.
__device__ __forceinline__ int load_tracker(void const* base, int64_t slot, int64_t stride) {
  int64_t const offset =
      static_cast<int64_t>(static_cast<int32_t>(slot)) * static_cast<int32_t>(stride);
  return reinterpret_cast<int32_t const*>(base)[offset];
}

// softplus as the Triton kernels write it, log(exp(x) + 1), identity above 20.
__device__ __forceinline__ float softplus20(float x) { return x <= 20.f ? logf(expf(x) + 1.f) : x; }

// ROWS consecutive bf16 values kept packed (one 2 * ROWS byte access; 16-byte aligned at
// ROWS = 8); element j is widened where it is used, so the carrier costs ROWS / 2 registers
// instead of ROWS.
template <int ROWS>
struct Bf16Rows {
  uint32_t w[(ROWS + 1) / 2];
};
template <int ROWS>
__device__ __forceinline__ Bf16Rows<ROWS> load_bf16_rows_packed(uint16_t const* p) {
  Bf16Rows<ROWS> r;
  if constexpr (ROWS == 8) {
#if defined(FLASHINFER_SSU_ROWS_EMULATION)
    for (int i = 0; i < 4; ++i) r.w[i] = reinterpret_cast<uint32_t const*>(p)[i];
#else
    uint4 const v = *reinterpret_cast<uint4 const*>(p);
    r.w[0] = v.x;
    r.w[1] = v.y;
    r.w[2] = v.z;
    r.w[3] = v.w;
#endif
  } else if constexpr (ROWS == 4) {
    uint64_t const v = *reinterpret_cast<uint64_t const*>(p);
    r.w[0] = static_cast<uint32_t>(v);
    r.w[1] = static_cast<uint32_t>(v >> 32);
  } else if constexpr (ROWS == 2) {
    r.w[0] = *reinterpret_cast<uint32_t const*>(p);
  } else {
    r.w[0] = p[0];
  }
  return r;
}
template <int ROWS>
__device__ __forceinline__ float bf16_rows_get(Bf16Rows<ROWS> const& r, int j) {
  uint32_t const w = r.w[j / 2];
  return __uint_as_float((j & 1) ? (w & 0xffff0000u) : (w << 16));
}

// Sums of ROWS rows over the LANES_PER_ROW lanes that own them. While a lane still holds more
// than one row, the two halves of the owner group split the rows between them (each half
// sends the rows the other keeps), so a stage costs half as many shuffles as it has rows; the
// pairs added and their order are those of reduce_row. On return the lane holds the sum of
// row member / (LANES_PER_ROW / ROWS).
template <int LANES_PER_ROW, int ROWS>
__device__ __forceinline__ float reduce_rows(float (&v)[ROWS], int member) {
  int n = ROWS;
#pragma unroll
  for (int off = LANES_PER_ROW / 2; off >= 1; off >>= 1) {
    if (n > 1) {
      int const half = n / 2;
      bool const upper = (member & off) != 0;
#pragma unroll
      for (int i = 0; i < half; ++i) {
        float const keep = upper ? v[half + i] : v[i];
        float const send = upper ? v[i] : v[half + i];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, send, off);
      }
      n = half;
    } else {
      v[0] += __shfl_xor_sync(0xffffffffu, v[0], off);
    }
  }
  return v[0];
}

// Lane geometry shared by both kernels: LANES_PER_ROW lanes own one row of DSTATE columns,
// kColsPerLane columns each; a warp holds 32 / LANES_PER_ROW owner groups.
template <int DSTATE>
struct Geometry {
  static constexpr int LANES_PER_ROW = DSTATE / kColsPerLane;
  static constexpr int OWNERS_PER_WARP = 32 / LANES_PER_ROW;
  static constexpr int OWNERS = kWarps * OWNERS_PER_WARP;
  static_assert(DSTATE % kColsPerLane == 0, "DSTATE must be a multiple of 8");
  static_assert(LANES_PER_ROW == 8 || LANES_PER_ROW == 16 || LANES_PER_ROW == 32,
                "DSTATE must be 64, 128 or 256");
};

// -------------------------------------------------------------------------------------------
// Precompute. One CTA per (row, group).
// -------------------------------------------------------------------------------------------
template <typename input_t, typename dt_t, typename weight_t, typename matrixA_t,
          typename stateIndex_t, int MAX_WINDOW, int DIM, int DSTATE, int HEADS_PER_GROUP,
          bool DT_SOFTPLUS>
__global__ void checkpointing_ssu_rows_precompute_kernel(CheckpointingSsuParams params) {
  using G = Geometry<DSTATE>;
  constexpr int LPR = G::LANES_PER_ROW;
  constexpr int RING = MAX_WINDOW + 1;
  constexpr int P_OWNERS = G::OWNERS_PER_WARP;  // owner groups of this kernel's single warp
  constexpr int HEAD_ITERS = (HEADS_PER_GROUP + P_OWNERS - 1) / P_OWNERS;
  // The ring's C.B products are formed in passes: owner group q takes the entries q,
  // q + P_OWNERS, ..., RING_ROWS of them per pass.
  constexpr int RING_SLOTS = (MAX_WINDOW + P_OWNERS - 1) / P_OWNERS;
  constexpr int RING_ROWS = ring_rows_per_pass(RING_SLOTS);
  constexpr int RING_PASSES = (RING_SLOTS + RING_ROWS - 1) / RING_ROWS;
  static_assert(is_bf16<input_t>, "rows checkpointing SSU needs bfloat16 activations");
  static_assert(MAX_WINDOW >= 1 && MAX_WINDOW <= LPR && MAX_WINDOW <= 16,
                "one lane per ring entry: MAX_WINDOW <= min(DSTATE / 8, 16)");
  static_assert(RING_ROWS <= LPR, "one lane group per ring row of a pass");

  // The main may be launched now. A block of it issues its own unit's first state loads, then
  // waits for this kernel before it reads the scratch or claims a unit.
  cudaTriggerProgrammaticLaunchCompletion();

  int const seq = blockIdx.x;
  int const group = blockIdx.y;
  int const lane = threadIdx.x & 31;
  int const warp = threadIdx.x >> 5;
  int const member = lane % LPR;
  int const owner = warp * G::OWNERS_PER_WARP + lane / LPR;
  int const col0 = member * kColsPerLane;

  if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0) {
    // Ahead of the pad return below. The launcher starts this kernel behind every kernel before
    // it, so a rows call that shares the scratch has made its last claim from this counter.
    reinterpret_cast<int32_t*>(params.rows_scratch)[kScratchWorkCounter] = 0;
  }

  auto const* __restrict__ sbi = reinterpret_cast<stateIndex_t const*>(params.state_batch_indices);
  int64_t const slot = sbi ? static_cast<int64_t>(sbi[seq]) : static_cast<int64_t>(seq);
  if (slot == params.pad_slot_id) return;

  int const prev_k = load_tracker(params.prev_num_accepted, slot, params.prev_num_accepted_stride);
  int const ring_start = load_tracker(params.ring_start, slot, params.ring_start_stride);
  bool const fold = fold_due<MAX_WINDOW>(params.rows_fold_mask, slot, prev_k);
  int write_row = ring_start + prev_k;
  if (write_row >= RING) write_row -= RING;

  float c[8], b_new[8];
  int64_t const bc_index = static_cast<int64_t>(group) * DSTATE + col0;
  load_bf16x8(params.C, seq * params.C_stride_seq + bc_index, c);
  load_bf16x8(params.B, seq * params.B_stride_seq + bc_index, b_new);

  float bc_new = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) bc_new += b_new[e] * c[e];
  bc_new = reduce_row<LPR>(bc_new);

  // C.B_k for the ring entry this lane stands for (no-write steps only).
  int64_t const ring_b_base =
      slot * params.B_cache_stride_seq + static_cast<int64_t>(group) * params.B_cache_stride_group;
  if (!fold && member < prev_k) {
    int row = ring_start + member;
    if (row >= RING) row -= RING;
    auto const* line = reinterpret_cast<uint16_t const*>(params.B_cache) + ring_b_base +
                       row * params.B_cache_stride_pos;
#pragma unroll
    for (int l = owner % (DSTATE / kLineElems16); l < DSTATE / kLineElems16;
         l += G::OWNERS_PER_WARP) {
      prefetch_line(line + l * kLineElems16);
    }
  }
  float bc_mine = 0.f;
  if (!fold && prev_k > 0) {
    // Entry `member` is row at_row of pass at_pass in owner group member % P_OWNERS; after
    // reduce_rows its sum is on the lanes at_lane .. at_lane + LPR / RING_ROWS - 1.
    int const at_pass = member / P_OWNERS / RING_ROWS;
    int const at_row = member / P_OWNERS % RING_ROWS;
    int const at_lane = member % P_OWNERS * LPR + at_row * (LPR / RING_ROWS);
    auto const* ring_b = reinterpret_cast<uint16_t const*>(params.B_cache) + ring_b_base + col0;
#pragma unroll
    for (int pass = 0; pass < RING_PASSES; ++pass) {
      if (pass * RING_ROWS * P_OWNERS < prev_k) {
        // Every row of the pass is loaded before any is used. Past the ring's end the last
        // entry is read again; nothing uses that sum.
        Bf16Rows<8> b_old[RING_ROWS];
#pragma unroll
        for (int j = 0; j < RING_ROWS; ++j) {
          int k = (pass * RING_ROWS + j) * P_OWNERS + owner;
          if (k >= prev_k) k = prev_k - 1;
          int row = ring_start + k;
          if (row >= RING) row -= RING;
          b_old[j] = load_bf16_rows_packed<8>(ring_b + row * params.B_cache_stride_pos);
        }
        // The rows' eight-element partials advance together, one element at a time.
        float partial[RING_ROWS];
#pragma unroll
        for (int j = 0; j < RING_ROWS; ++j) partial[j] = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
#pragma unroll
          for (int j = 0; j < RING_ROWS; ++j) partial[j] += bf16_rows_get<8>(b_old[j], e) * c[e];
        }
        float const sum = reduce_rows<LPR, RING_ROWS>(partial, member);
        float const mine = __shfl_sync(0xffffffffu, sum, at_lane);
        if (pass == at_pass) bc_mine = mine;
      }
    }
  }

  // Append the new B row (bit copy). Every ring row read above is a different row.
  if (owner == 0) {
    auto const* __restrict__ src =
        reinterpret_cast<uint16_t const*>(params.B) + seq * params.B_stride_seq + bc_index;
    auto* __restrict__ dst = reinterpret_cast<uint16_t*>(params.B_cache) + ring_b_base +
                             write_row * params.B_cache_stride_pos + col0;
#pragma unroll
    for (int e = 0; e < 8; ++e) dst[e] = src[e];
  }

  auto const* __restrict__ dt_ring = reinterpret_cast<float const*>(params.dt_cache);
  auto* __restrict__ dt_ring_w = reinterpret_cast<float*>(params.dt_cache);
  auto* __restrict__ scratch = reinterpret_cast<float*>(params.rows_scratch);
  int const owner_lane0 = lane - member;

  // Owner group q handles heads q, q + OWNERS, ... of this group, one ring entry per lane.
#pragma unroll 1
  for (int iter = 0; iter < HEAD_ITERS; ++iter) {
    int const head_in_group = owner + iter * P_OWNERS;
    bool const active = head_in_group < HEADS_PER_GROUP;
    int const head = group * HEADS_PER_GROUP + (active ? head_in_group : 0);

    float const a = load_scalar<matrixA_t>(params.A, head);
    float dt_new = load_scalar<dt_t>(params.dt, seq * params.dt_stride_seq + head);
    if (params.dt_bias) dt_new += load_scalar<weight_t>(params.dt_bias, head);
    if constexpr (DT_SOFTPLUS) dt_new = softplus20(dt_new);
    float const d_skip = params.D ? load_scalar<weight_t>(params.D, head) : 0.f;
    float const cum_new = a * dt_new;

    int64_t const dt_base = slot * params.dt_cache_stride_seq +
                            static_cast<int64_t>(head) * params.dt_cache_stride_head;
    int row = ring_start + member;
    if (row >= RING) row -= RING;
    float const dt_old = (member < prev_k) ? dt_ring[dt_base + row] : 0.f;

    // dt of every ring token after this lane's entry, summed directly (a difference of two
    // prefix sums would lose the low bits of the short suffixes): start from the next entry's
    // dt and take an inclusive suffix sum over the owner group.
    float later = __shfl_down_sync(0xffffffffu, dt_old, 1);
    if (member == LPR - 1) later = 0.f;
#pragma unroll
    for (int off = 1; off < LPR; off <<= 1) {
      float const down = __shfl_down_sync(0xffffffffu, later, off);
      if (member + off < LPR) later += down;
    }
    // All of the ring: entry 0's own dt plus everything after it.
    float const total_old = __shfl_sync(0xffffffffu, dt_old + later, owner_lane0);

    float coefficient = 0.f;
    float decay_readout, decay_fold;
    if (fold) {
      if (member < prev_k) coefficient = expf(a * later) * dt_old;
      decay_readout = expf(cum_new);
      decay_fold = expf(a * total_old);
    } else {
      if (member < prev_k) coefficient = bc_mine * expf(a * (dt_new + later)) * dt_old;
      decay_readout = expf(a * (dt_new + total_old));
      decay_fold = 1.f;
    }

    if (active) {
      int64_t const scratch_base =
          (static_cast<int64_t>(seq) * params.nheads + head) * kScratchFloats;
      if (member < MAX_WINDOW) scratch[scratch_base + member] = coefficient;
      if (member == 0) {
        scratch[scratch_base + kScratchDecayReadout] = decay_readout;
        scratch[scratch_base + kScratchCbD] = dt_new * bc_new + d_skip;
        scratch[scratch_base + kScratchDecayFold] = decay_fold;
        dt_ring_w[dt_base + write_row] = dt_new;
      }
    }
  }
}

// -------------------------------------------------------------------------------------------
// Main. Persistent blocks over (row, head) units, head fastest. Block b starts with unit b and
// loads its first state rows before it waits for the precompute; its later units are claimed
// from a counter the precompute zeroed, so a block whose units write this step claims fewer.
//
// Registers are the budget (64 per thread at MIN_BLOCKS = 8): a lane keeps PREFETCH_ROWS x 8
// state values and its 8 C values live across a unit. The small loads of a trip (the lane's
// ring entry, the leaders' x) are issued right behind the state loads, and the rows of a trip
// are reduced together, so their sums land on PREFETCH_ROWS different lanes and one block of
// stores per trip writes the output and appends x.
// -------------------------------------------------------------------------------------------
template <typename input_t, typename stateIndex_t, int MAX_WINDOW, int DIM, int DSTATE,
          int HEADS_PER_GROUP, int NGROUPS, int PREFETCH_ROWS, int MIN_BLOCKS, bool WIDE_STATE,
          bool HAS_Z, bool SIGNAL_DOWNSTREAM>
__global__ __launch_bounds__(kThreads, MIN_BLOCKS) void checkpointing_ssu_rows_main_kernel(
    CheckpointingSsuParams params) {
  using G = Geometry<DSTATE>;
  constexpr int LPR = G::LANES_PER_ROW;
  constexpr int RING = MAX_WINDOW + 1;
  constexpr int NHEADS = NGROUPS * HEADS_PER_GROUP;
  constexpr int ROWS_PER_OWNER = DIM / G::OWNERS;
  constexpr int TRIPS = ROWS_PER_OWNER / PREFETCH_ROWS;
  constexpr int LANES_PER_SUM = LPR / PREFETCH_ROWS;
  static_assert(is_bf16<input_t>, "rows checkpointing SSU needs bfloat16 activations");
  static_assert(MAX_WINDOW >= 1 && MAX_WINDOW <= LPR && MAX_WINDOW <= 16,
                "one lane per ring entry: MAX_WINDOW <= min(DSTATE / 8, 16)");
  static_assert(DIM % G::OWNERS == 0 && ROWS_PER_OWNER % PREFETCH_ROWS == 0,
                "DIM must split into whole trips of PREFETCH_ROWS rows per owner group");
  static_assert(PREFETCH_ROWS <= LPR, "one lane group per row of a trip");

  if constexpr (SIGNAL_DOWNSTREAM) cudaTriggerProgrammaticLaunchCompletion();

  int const lane = threadIdx.x & 31;
  int const member = lane % LPR;
  int const first_row = ((threadIdx.x >> 5) * G::OWNERS_PER_WARP + lane / LPR) * ROWS_PER_OWNER;
  int const col0 = member * kColsPerLane;
  // The row of a trip whose sum this lane holds after reduce_rows, and the lane that writes it.
  int const sum_row = member / LANES_PER_SUM;
  bool const leader = member % LANES_PER_SUM == 0;

  auto const* __restrict__ sbi = reinterpret_cast<stateIndex_t const*>(params.state_batch_indices);
  int const total_work = static_cast<int>(params.batch) * NHEADS;
  __shared__ int sh_work;
  int* const counter = reinterpret_cast<int*>(params.rows_scratch) + kScratchWorkCounter;
  // Claims the block's next unit from the counter the precompute zeroed, which hands out the
  // units past the grid's own. The caller reads threadIdx: read in here, the compiler no longer
  // keeps the bound the launch bounds put on it (one more instruction per use).
  auto const claim = [&](bool first_thread) {
    if (first_thread) sh_work = atomicAdd(counter, 1) + gridDim.x;
    __syncthreads();
    int const claimed = sh_work;
    __syncthreads();
    return claimed;
  };
  // Block b starts with unit b, which no claim hands out, and waits for the precompute inside
  // it, behind its first state loads. It claims at the end of every unit.
  int work = blockIdx.x;

#pragma unroll 1
  while (work < total_work) {
    bool const own_unit = work < static_cast<int>(gridDim.x);
    int const seq = work / NHEADS;
    int const head = work % NHEADS;
    int64_t const slot = sbi ? static_cast<int64_t>(sbi[seq]) : static_cast<int64_t>(seq);
    int64_t const head_dim0 = static_cast<int64_t>(head) * DIM + first_row;
    if (slot == params.pad_slot_id) {
      if (own_unit) cudaGridDependencySynchronize();  // nothing is stored ahead of the wait
      if (params.zero_pad_output && member == 0) {
        uint16_t* const out_rows =
            reinterpret_cast<uint16_t*>(params.output) + seq * params.out_stride_seq + head_dim0;
#pragma unroll
        for (int j = 0; j < ROWS_PER_OWNER; ++j) out_rows[j] = 0;
      }
      work = claim(threadIdx.x == 0);
      continue;
    }

    float* const state_rows = reinterpret_cast<float*>(params.state) +
                              slot * params.state_stride_seq + head_dim0 * DSTATE + col0;
    float rows[PREFETCH_ROWS][8];
#pragma unroll
    for (int j = 0; j < PREFETCH_ROWS; ++j)
      load_state8<WIDE_STATE>(state_rows + j * DSTATE, rows[j]);

    int const prev_k =
        load_tracker(params.prev_num_accepted, slot, params.prev_num_accepted_stride);
    bool const fold = fold_due<MAX_WINDOW>(params.rows_fold_mask, slot, prev_k);
    int const ring_start = load_tracker(params.ring_start, slot, params.ring_start_stride);
    uint16_t* const ring_rows = reinterpret_cast<uint16_t*>(params.x_cache) +
                                slot * params.x_cache_stride_seq +
                                static_cast<int64_t>(head) * params.x_cache_stride_head + first_row;
    uint16_t const* my_x_old;
    uint16_t* x_append;
    {
      int write_row = ring_start + prev_k;
      if (write_row >= RING) write_row -= RING;
      int my_row = ring_start + member;
      if (my_row >= RING) my_row -= RING;
      my_x_old = ring_rows + my_row * params.x_cache_stride_pos;
      x_append = ring_rows + write_row * params.x_cache_stride_pos;
    }
    bool const ring_term = !fold && member < prev_k;
    // The block's own unit waits here. So far it has read its slot index, its first state rows,
    // the cursors and the fold mask. The precompute writes none of them, and the launcher starts
    // it behind every kernel before it, so none of those is still running.
    if (own_unit) cudaGridDependencySynchronize();
    if (fold && member < prev_k) {
      // The fold walks every ring row once per trip: this lane asks for row `member` now, its
      // owner group's rows of x and one line of the B row per owner group.
      int my_row = ring_start + member;
      if (my_row >= RING) my_row -= RING;
      prefetch_line(my_x_old);
      auto const* line =
          reinterpret_cast<uint16_t const*>(params.B_cache) + slot * params.B_cache_stride_seq +
          static_cast<int64_t>(head / HEADS_PER_GROUP) * params.B_cache_stride_group +
          my_row * params.B_cache_stride_pos;
      int const owner_idx = first_row / ROWS_PER_OWNER;
#pragma unroll
      for (int l = owner_idx % (DSTATE / kLineElems16); l < DSTATE / kLineElems16; l += G::OWNERS) {
        prefetch_line(line + l * kLineElems16);
      }
    }

    float const* __restrict__ scratch =
        reinterpret_cast<float const*>(params.rows_scratch) +
        (static_cast<int64_t>(seq) * params.nheads + head) * kScratchFloats;
    float const my_coefficient = (ring_term && member < MAX_WINDOW) ? scratch[member] : 0.f;
    float const decay_readout = scratch[kScratchDecayReadout];
    float const cb_d = scratch[kScratchCbD];

    float c[8];
    load_bf16x8(
        params.C,
        seq * params.C_stride_seq + static_cast<int64_t>(head / HEADS_PER_GROUP) * DSTATE + col0,
        c);
    uint16_t const* const x_rows =
        reinterpret_cast<uint16_t const*>(params.x) + seq * params.x_stride_seq + head_dim0;

#pragma unroll 1
    for (int trip = 0; trip < TRIPS; ++trip) {
      int const r0 = trip * PREFETCH_ROWS;
      if (trip != 0) {
#pragma unroll
        for (int j = 0; j < PREFETCH_ROWS; ++j) {
          load_state8<WIDE_STATE>(state_rows + (r0 + j) * DSTATE, rows[j]);
        }
      }
      // Behind the state loads, before anything waits on them: this lane's ring entry for the
      // trip's rows, and the leaders' x (and z).
      Bf16Rows<PREFETCH_ROWS> x_ring{};
      if (ring_term) x_ring = load_bf16_rows_packed<PREFETCH_ROWS>(my_x_old + r0);
      uint16_t x_bits = 0;
      if (leader) x_bits = x_rows[r0 + sum_row];
      float zv = 0.f;
      if constexpr (HAS_Z) {
        if (leader) {
          zv = bf16_bits_to_f32(reinterpret_cast<uint16_t const*>(
              params.z)[seq * params.z_stride_seq + head_dim0 + r0 + sum_row]);
        }
      }

      if (fold) {
        float const decay_fold = scratch[kScratchDecayFold];
#pragma unroll
        for (int j = 0; j < PREFETCH_ROWS; ++j) {
#pragma unroll
          for (int e = 0; e < 8; ++e) rows[j][e] *= decay_fold;
        }
        // Warp-uniform row cursors: one row forward per ring entry, wrapping once.
        uint16_t const* b_row =
            reinterpret_cast<uint16_t const*>(params.B_cache) + slot * params.B_cache_stride_seq +
            static_cast<int64_t>(head / HEADS_PER_GROUP) * params.B_cache_stride_group +
            ring_start * params.B_cache_stride_pos;
        uint16_t const* x_row = reinterpret_cast<uint16_t const*>(params.x_cache) +
                                slot * params.x_cache_stride_seq +
                                static_cast<int64_t>(head) * params.x_cache_stride_head +
                                ring_start * params.x_cache_stride_pos + r0;
        int rows_to_wrap = RING - ring_start;
#pragma unroll 1
        for (int k = 0; k < prev_k; ++k) {
          float const coefficient = scratch[k];
          float b_old[8];
          load_bf16x8(b_row, col0, b_old);
          Bf16Rows<PREFETCH_ROWS> const x_k =
              load_bf16_rows_packed<PREFETCH_ROWS>(x_row + first_row);
#pragma unroll
          for (int j = 0; j < PREFETCH_ROWS; ++j) {
            float const xw = coefficient * bf16_rows_get<PREFETCH_ROWS>(x_k, j);
#pragma unroll
            for (int e = 0; e < 8; ++e) rows[j][e] += xw * b_old[e];
          }
          b_row += params.B_cache_stride_pos;
          x_row += params.x_cache_stride_pos;
          if (--rows_to_wrap == 0) {
            b_row -= RING * params.B_cache_stride_pos;
            x_row -= RING * params.x_cache_stride_pos;
          }
        }
#pragma unroll
        for (int j = 0; j < PREFETCH_ROWS; ++j) {
          store_state8<WIDE_STATE>(state_rows + (r0 + j) * DSTATE, rows[j]);
        }
      }

      float partial[PREFETCH_ROWS];
#pragma unroll
      for (int j = 0; j < PREFETCH_ROWS; ++j) {
        float p = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) p += rows[j][e] * c[e];
        p = rows_mul(p, decay_readout);
        if (ring_term) p = rows_fma(my_coefficient, bf16_rows_get<PREFETCH_ROWS>(x_ring, j), p);
        partial[j] = p;
      }
      float const row_sum = reduce_rows<LPR, PREFETCH_ROWS>(partial, member);
      if (leader) {
        float y = row_sum + cb_d * bf16_bits_to_f32(x_bits);
        if constexpr (HAS_Z) y *= zv / (1.f + expf(-zv));
        uint16_t* const out_rows =
            reinterpret_cast<uint16_t*>(params.output) + seq * params.out_stride_seq + head_dim0;
        out_rows[r0 + sum_row] = __bfloat16_as_ushort(__float2bfloat16(y));
        x_append[r0 + sum_row] = x_bits;
      }
    }
    work = claim(threadIdx.x == 0);
  }
}

}  // namespace flashinfer::mamba::checkpointing::rows

#endif  // FLASHINFER_MAMBA_KERNEL_CHECKPOINTING_SSU_ROWS_CUH_
