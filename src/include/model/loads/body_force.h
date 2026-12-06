#pragma once
#include "model/loads/base.h"
namespace torchfea
{
    /// Integrates a uniform three-component force density over a solid block.
    class BodyForce final : public BaseLoad
    {
      public:
        /// Returns the number of Cartesian force density parameters.
        size_t parameter_count() const override;
        /// Checks that the selected solid block belongs to the placed mesh.
        /// @param[in] p_load The load's stored definition.
        /// @param[in] p_part Placed mesh with named element blocks.
        /// @param[in] p_reference_count Number of reference points.
        void validate_target(const Load &p_load, const Part &p_part, size_t p_reference_count) const override;
        /// Marks the nodes belonging to the loaded block.
        /// @param[in] p_load The load's stored definition.
        /// @param[in] p_part Placed mesh with named element blocks.
        /// @param[in,out] p_active Markers in global node order.
        void mark_nodes(const Load &p_load, const Part &p_part, std::vector<bool> &p_active) const override;

        /// Initializes the loaded connectivity and its reference volume weights.
        /// @param[in] p_load The load's stored definition.
        /// @param[in] p_part Placed mesh with named element blocks.
        /// @param[in] p_reference Undeformed Cartesian coordinates in mesh order.
        void initialize(const Load &p_load, const Part &p_part, const Tensor &p_reference) override;

        /// Evaluates the potential of a uniform force density on a batch of solid elements.
        /// @param[in] p_positions Current Cartesian coordinates of shape [cell, node, axis].
        /// @param[in] p_group Index of the single solid connectivity group.
        /// @param[in] p_first_cell First solid cell in the batch.
        /// @param[in] p_parameters Force per unit reference volume in global Cartesian order.
        /// @param[in] p_derivatives Requests the nodal residual.
        /// @param[in] p_tangent Requests the zero local tangent with the residual.
        /// @return Per-cell energy and requested nodal derivatives in node-major order.
        EnergyEvaluation evaluate(const Tensor &p_positions, size_t p_group, int64_t p_first_cell,
                                  const Tensor &p_parameters, bool p_derivatives, bool p_tangent) const override;

      private:
        /// Stores signed volume integrals of the shape functions in cell and local node order.
        Tensor m_nodal_weights;
    };
} // namespace torchfea
