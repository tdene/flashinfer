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
#ifndef FLASHINFER_MAMBA_CHECKPOINTING_SSU_ROWS_CUH_
#define FLASHINFER_MAMBA_CHECKPOINTING_SSU_ROWS_CUH_

#include <cuda_runtime.h>

#include "checkpointing_ssu.cuh"

namespace flashinfer::mamba::checkpointing {

// Rows path: precompute + persistent main in fp32 arithmetic (kernel_checkpointing_ssu_rows.cuh).
// Defined in launch_checkpointing_ssu_rows.cuh and instantiated in its own translation unit,
// which is built without fast math. ctas_per_sm and prefetch_rows are 0 for the defaults.
template <typename input_t, typename dt_t, typename weight_t, typename matrixA_t, typename state_t,
          typename stateIndex_t>
void launchCheckpointingSsuRows(CheckpointingSsuParams& params, int ctas_per_sm, int prefetch_rows,
                                cudaStream_t stream);

}  // namespace flashinfer::mamba::checkpointing

#endif  // FLASHINFER_MAMBA_CHECKPOINTING_SSU_ROWS_CUH_
