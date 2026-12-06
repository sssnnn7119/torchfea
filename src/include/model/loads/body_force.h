#pragma once
#include "model/loads/base.h"
namespace torchfea
{
    /// Integrates a uniform three-component force density over a solid block.
    class BodyForce final : public ContinuousLoad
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

      private:
        /// Builds one volume integration block per force component.
        /// @param[in] p_load The load's stored definition.
        /// @param[in] p_part Placed mesh with named element blocks.
        /// @param[in] p_reference Undeformed Cartesian coordinates in mesh order.
        /// @return Integration blocks in Cartesian component order.
        std::vector<Component> integration_blocks(const Load &p_load, const Part &p_part,
                                                   const Tensor &p_reference) const override;
    };

    /// Integrates one Cartesian component of a uniform force density on a solid block.
    class BodyForceBlock final : public EnergyBlock
    {
        Tensor m_nodal_weights;
        int m_axis;

      public:
        /// Prepares the volume integration cells for a body force.
        ///
        /// @param[in] p_type Type.
        /// @param[in] p_indices Zero-based indices into the corresponding data.
        /// @param[in] p_reference Index of the reference point in assembly order.
        /// @param[in] p_axis Coordinate axis used for this rotation.
        BodyForceBlock(const std::string &p_type, const std::vector<int32_t> &p_indices,
                       const Tensor &p_reference, int p_axis);
        /// Evaluates the potential and its requested derivatives.
        ///
        /// @param[in] p_positions Current Cartesian coordinates in mesh order.
        /// @param[in] p_first_cell Offset of the first cell in the block.
        /// @param[in] p_derivatives Whether to compute the first derivative.
        /// @param[in] p_tangent Whether to assemble the tangent as well as the residual.
        /// @return Potential energy and the requested derivative fields.
        CellResponse evaluate(const Tensor &p_positions, int64_t p_first_cell, bool p_derivatives,
                              bool p_tangent = true) const override;
    };
} // namespace torchfea
