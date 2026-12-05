#pragma once
#include "model/assembly.h"
#include <cstdint>

namespace torchfea
{
    /// Publishes an immutable assembly snapshot for graph-preserving LibTorch calls.
    /// @param[in] p_assembly Assembly to copy while the model lock is held.
    /// @return Process-local identifier owned by the caller until release_tensor_assembly.
    int64_t share_tensor_assembly(const Assembly &p_assembly);
    /// Resolves a registered assembly snapshot.
    ///
    /// @param[in] p_id Handle identifying a registered assembly snapshot.
    /// @return Registered assembly snapshot.
    std::shared_ptr<const Assembly> get_tensor_assembly(int64_t p_id);
    /// Checks that coordinate and load tensors match the assembly.
    ///
    /// @param[in] p_assembly Geometry, constraints and loads of the analysis.
    /// @param[in] p_gc Independent generalized coordinates.
    /// @param[in] p_nodes Nodal coordinates in mesh order.
    /// @param[in] p_loads Load parameters in native assembly order.
    void check_assembly_inputs(const Assembly &p_assembly, const Tensor &p_gc, const Tensor &p_nodes,
                               const Tensor &p_loads);
    /// Applies material regions and their parameter tensors from a compatible snapshot.
    ///
    /// @param[in,out] p_assembly Geometry, constraints and loads of the analysis.
    /// @param[in] p_id Handle identifying a registered assembly snapshot.
    void apply_material_snapshot(Assembly &p_assembly, int64_t p_id);
    /// Releases the caller's reference to the registered snapshot.
    /// @param[in] p_id Identifier returned by share_tensor_assembly.
    void release_tensor_assembly(int64_t p_id);
} // namespace torchfea
