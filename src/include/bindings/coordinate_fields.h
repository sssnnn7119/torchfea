#pragma once
#include "model/assembly.h"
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

    /// Resolves the target and redundant coordinate indices of a boundary or rigid coupling.
    /// @param[in,out] p_object Condition receiving the resolved indices and offsets.
    /// @param[in] p_assembly Assembly with registered targets and allocated redundant coordinates.
    void initialize_condition(DefinitionFields &p_object, const Assembly &p_assembly);

    /// Returns the input or output DOFs of an initialized rigid coupling.
    /// @param[in] p_couple Initialized rigid coupling.
    /// @param[in] p_offsets Prefix sums of redundant coordinate counts.
    /// @param[in] p_input Selects reference-point inputs if true, otherwise coupled-node outputs.
    /// @return Flat zero-based redundant DOF indices in assembly order.
    Tensor couple_dofs(const DefinitionFields &p_couple, const std::vector<int64_t> &p_offsets,
                       bool p_input);
    /// Applies the constraint or boundary projection to its redundant coordinate field.
    /// @param[in] p_object Initialized boundary or constraint definition.
    /// @param[in] p_RGC Redundant coordinates in assembly order.
    /// @return Index and replacement value of the affected coordinate block.
    std::tuple<int64_t, Tensor> condition_coordinate(const c10::intrusive_ptr<DefinitionFields> &p_object,
                                                    const std::vector<Tensor> &p_RGC);
    /// Marks specified axes of the existing mask.
    void mark_components(Tensor, const std::optional<Tensor> &, const std::optional<std::vector<int64_t>> &,
                         bool);
} // namespace torchfea
