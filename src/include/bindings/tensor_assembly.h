#pragma once
#include "model/assembly.h"
#include <cstdint>

namespace torchfea
{
    /// Publishes an immutable assembly snapshot for graph-preserving LibTorch calls.
    /// @param[in] p_assembly Initialized assembly moved into the registry without editable bindings.
    /// @return Process-local identifier owned by the caller until release_tensor_assembly.
    int64_t share_tensor_assembly(Assembly p_assembly);
    /// Resolves a registered assembly snapshot.
    ///
    /// @param[in] p_id Handle identifying a registered assembly snapshot.
    /// @return Registered assembly snapshot.
    std::shared_ptr<const Assembly> get_tensor_assembly(int64_t p_id);
    /// Checks independent coordinates accepted by the tensor bindings.
    /// @param[in] p_gc Independent generalized coordinates.
    void check_generalized_coordinates(const Tensor &p_gc);
    /// Copies an assembly and applies optional tensor inputs supplied through a binding.
    /// @param[in] p_assembly Assembly whose numerical model is copied.
    /// @param[in] p_nodes Optional undeformed nodes in mesh order.
    /// @param[in] p_loads Optional load parameters in assembly order.
    /// @return Numerical assembly owning the tensors used to evaluate its response.
    Assembly copy_assembly(const Assembly &p_assembly, const std::optional<Tensor> &p_nodes = {},
                           const std::optional<Tensor> &p_loads = {});
    /// Returns whether the numerical model carries differentiable geometry or parameters.
    /// @param[in] p_assembly Assembly that supplies the design tensors.
    /// @return Whether an equilibrium adjoint or differentiable field graph is needed.
    bool assembly_requires_grad(const Assembly &p_assembly);
    /// Releases the caller's reference to the registered snapshot.
    /// @param[in] p_id Identifier returned by share_tensor_assembly.
    void release_tensor_assembly(int64_t p_id);
} // namespace torchfea
