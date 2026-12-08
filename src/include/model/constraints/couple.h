#pragma once
#include "model/constraints/base.h"
#include "utils/tensor.h"
namespace torchfea
{
    struct Couple : BaseConstraint
    {
        friend class DefinitionFields;

        std::string m_instance_name; ///< Instance owning the coupled nodes.
        std::string m_set_nodes_name; ///< Local node set controlled by the reference point.
        int m_reference_point = -1; ///< Placed reference-point index for the C API.
        std::string m_name; ///< Registered name when stored in the placed mesh.

        /// Creates a coupling for archive reconstruction.
        Couple() = default;
        /// Couples a named node set to a named reference point.
        /// @param[in] p_instance_name Instance owning the node set.
        /// @param[in] p_set_nodes_name Local node-set name.
        /// @param[in] p_rp_name Reference point driving the node set.
        Couple(std::string p_instance_name, std::string p_set_nodes_name, std::string p_rp_name);
        /// Couples a named node set to an existing reference point.
        /// @param[in] p_instance Instance owning the node set.
        /// @param[in] p_node_set Local node-set name.
        /// @param[in] p_reference_point Index of the controlling reference point.
        /// @param[in] p_name Constraint name.
        Couple(std::string p_instance, std::string p_node_set, int p_reference_point, std::string p_name);

        /// Binds the coupling's reference offsets and coordinate blocks.
        /// @param[in] p_assembly Assembly owning the registered targets.
        void initialize(const Assembly &p_assembly) override;
        /// Returns the six flattened reference-point input degrees of freedom.
        /// @return Input DOF indices in assembly order.
        Tensor get_input_dofs() const;
        /// Returns the flattened degrees of freedom that this coupling replaces.
        /// @return Nodal DOF indices in assembly order.
        Tensor get_output_dofs() const;
        /// Replaces the coupled nodal coordinates by rigid motion about the reference point.
        /// @param[in] p_RGC Redundant coordinate blocks in assembly order.
        /// @return Coordinates with the coupled node rows replaced.
        std::vector<Tensor> modify_RGC(std::vector<Tensor> p_RGC) const override;
        /// Retains the reference point and removes its dependent nodes.
        /// @param[in] p_RGC_remain_index Retained-coordinate masks in assembly order.
        /// @return Updated masks.
        std::vector<Tensor> set_required_DoFs(std::vector<Tensor> p_RGC_remain_index) const override;
        /// Returns the coupling's residual and optional sparse tangent corrections.
        /// @param[in] p_RGC Redundant coordinate blocks in assembly order.
        /// @param[in] p_R0 Assembled residual before eliminating coupled DOFs.
        /// @param[in] p_K_indices Optional COO tangent indices in assembly order.
        /// @param[in] p_K_values Optional COO tangent values.
        /// @param[in] p_if_onlyforce Only return the residual when true.
        /// @return Residual, plus COO indices and values when requested.
        std::tuple<Tensor, Tensor, Tensor> modify_R_K(at::TensorList p_RGC, const Tensor &p_R0,
                                                     const std::optional<Tensor> &p_K_indices,
                                                     const std::optional<Tensor> &p_K_values, bool p_if_onlyforce) const;

        /// Assigns the reference point to each node of this rigid coupling.
        /// @param[in] p_assembly Assembly providing the placed nodes and named sets.
        /// @param[in] p_reference_count Number of available reference points.
        /// @param[in,out] p_owners Controlling reference-point index per node, or -1 when unassigned.
        void assign_owners(const Assembly &p_assembly, size_t p_reference_count,
                           std::span<int> p_owners) const override;

      private:
        std::string m_rp_name; ///< Reference point controlling the coupled nodes.
        Tensor m_indexNodes; ///< Sorted local nodes of the coupled set.
        Tensor m_ref_location; ///< Local positions relative to the rotation center.
        int64_t m_couple_index = -1; ///< Output RGC block.
        int64_t m_rp_index = -1; ///< Reference-point input RGC block.
        int64_t m_instance_RGC_index = -1; ///< RGC block of the instance.
        int64_t m_node_start = 0; ///< Flattened starting offset of the output block.
        int64_t m_rp_start = 0; ///< Flattened starting offset of the reference-point block.
        int64_t m_node_count = 0; ///< Number of nodes in the target instance.

        /// Contracts the rotation derivatives with the reference offsets of the coupled nodes.
        /// @param[in] p_RGC Redundant coordinate blocks in assembly order.
        /// @return First and second derivatives of the nodal displacements.
        std::tuple<Tensor, Tensor> _calculate_Ydotz(at::TensorList p_RGC) const;
    };
} // namespace torchfea
