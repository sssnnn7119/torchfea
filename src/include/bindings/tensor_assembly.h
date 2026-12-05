#pragma once
#include "model/assembly.h"
#include <cstdint>

namespace torchfea
{
    /// Publishes an immutable assembly snapshot for graph-preserving LibTorch calls.
    /// @param[in] p_assembly Assembly to copy while the model lock is held.
    /// @return Process-local identifier owned by the caller until release_tensor_assembly.
    int64_t share_tensor_assembly(const Assembly &p_assembly);
    /// Releases the caller's reference to the registered snapshot.
    /// @param[in] p_id Identifier returned by share_tensor_assembly.
    void release_tensor_assembly(int64_t p_id);
}
