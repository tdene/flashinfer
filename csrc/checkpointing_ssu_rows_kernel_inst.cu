// clang-format off
#include "checkpointing_ssu_config.inc"
#include <flashinfer/mamba/launch_checkpointing_ssu_rows.cuh>
// clang-format on

// Built without fast math (see flashinfer/jit/mamba/checkpointing_ssu.py): the precompute's
// exp / log are the library ones.

namespace flashinfer::mamba::checkpointing {

template void launchCheckpointingSsuRows<input_t, dt_t, weight_t, matrixA_t, state_t, stateIndex_t>(
    CheckpointingSsuParams&, int, int, cudaStream_t);

}  // namespace flashinfer::mamba::checkpointing
