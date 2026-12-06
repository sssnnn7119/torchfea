#pragma once
#include "model/assembly_definition.h"
#include "utils/tensor.h"

namespace torchfea
{
    /// Initializes Boundary_Condition from its public constructor arguments.
    void initialize_boundary_condition(DefinitionFields &p_fields, const std::string &p_instance_name,
                                       const std::string &p_set_nodes_name, const c10::IValue &p_components);
    /// Initializes Boundary_Condition_RP from its public constructor arguments.
    void initialize_boundary_condition_rp(DefinitionFields &p_fields, const std::string &p_rp_name,
                                          const c10::IValue &p_components);
    /// Initializes Couple from its public constructor arguments.
    void initialize_couple(DefinitionFields &p_fields, const std::string &p_instance_name,
                           const std::string &p_set_nodes_name, const std::string &p_rp_name);

    /// Binds constraint and boundary indices to their live native assembly definition.
    void initialize_condition(const c10::intrusive_ptr<DefinitionFields> &p_object,
                              const c10::intrusive_ptr<AssemblyDefinition> &p_assembly);
    /// Displaces coupled nodes using the reference point's rigid motion.
    Tensor rigid_displacement(const Tensor &, const Tensor &, const Tensor &, const Tensor &);
    /// Contracts analytic rotation derivatives with reference offsets.
    std::tuple<Tensor, Tensor> offset_derivatives(const Tensor &, const Tensor &);
    /// Clears the prescribed degrees of freedom on a coordinate block.
    Tensor project_components(const Tensor &, const std::optional<Tensor> &, at::IntArrayRef);
    /// Marks specified axes of the existing mask.
    void mark_components(Tensor, const std::optional<Tensor> &, const std::optional<std::vector<int64_t>> &,
                         bool);
    /// Reduces the force and optional tangent onto the rigid reference.
    std::tuple<Tensor, Tensor, Tensor> reduce_couple(const Tensor &p_nodes, const Tensor &p_first,
                                                     const Tensor &p_second, const Tensor &p_residual,
                                                     int64_t p_node_start, int64_t p_rp_start,
                                                     int64_t p_node_count,
                                                     const std::optional<Tensor> &p_indices,
                                                     const std::optional<Tensor> &p_values);
} // namespace torchfea
