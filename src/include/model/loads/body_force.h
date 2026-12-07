#pragma once
#include "model/loads/base.h"
namespace torchfea
{
    /// Integrates a uniform three-component force density over a solid block.
    class BodyForce final : public ContinuousLoad
    {
      public:
        /// Stores the instance, element and prescribed force density.
        /// @param[in] p_instance Registered instance name.
        /// @param[in] p_element Element name on the instance's part.
        /// @param[in] p_density Three prescribed Cartesian density components.
        BodyForce(std::string p_instance, std::string p_element, Tensor p_density);

        /// Checks that the selected solid block belongs to the placed mesh.
        /// @param[in] p_part Placed mesh with named element blocks.
        /// @param[in] p_reference_count Number of reference points.
        void validate_target(const Part &p_part, size_t p_reference_count) const override;
        /// Marks the Cartesian DOFs of the loaded cells.
        /// @param[in] p_part Placed mesh with named element blocks.
        /// @param[in,out] p_active Markers in full RGC order.
        void mark_dofs(const Part &p_part, std::vector<bool> &p_active) const override;

        /// Initializes this load using the placed assembly.
        /// @param[in] p_assembly Analysis supplying the mesh and reference coordinates.
        void initialize(const AssemblyAnalysis &p_assembly) override;

        /// Returns the constant body-force residual.
        /// @param[in] p_rgc Current redundant displacements and rotations, unused for this load.
        /// @param[in] p_tangent Requests the tangent, which has no entries for this load.
        /// @return Signed residual entries indexed in the full RGC layout.
        EquilibriumContribution assemble_rgc(const Tensor &p_rgc, bool p_tangent = true) const override;
        /// Evaluates the body-force potential at the displaced solid nodes.
        /// @param[in] p_rgc Current redundant displacements and rotations.
        /// @return Scalar potential of the loaded block.
        Tensor potential_energy(const Tensor &p_rgc) const override;

      private:
        /// Records the selected target for export.
        /// @param[in,out] p_definition Numerical record receiving the target.
        void describe_target(Load &p_definition) const override;

        std::string m_instance; ///< Registered instance name.
        std::string m_element; ///< Loaded element name.
        /// Stores signed volume integrals of the shape functions in cell and local node order.
        Tensor m_nodal_weights;
        Tensor m_dof_indices; ///< Flat RGC indices in cell, node and axis order.
        Tensor m_reference_positions; ///< Loaded reference coordinates in the same flat order.
    };
} // namespace torchfea
