#pragma once
#include "model/loads/base.h"

namespace torchfea
{
    /// Applies a three-component load to a reference point's translation or rotation.
    class ReferencePointLoad : public ContinuousLoad
    {
      public:
        /// Checks that the referenced point has been registered.
        /// @param[in] p_part Placed mesh.
        /// @param[in] p_reference_count Number of reference points.
        void validate_target(const Part &p_part, size_t p_reference_count) const override;
        /// Marks the affected translation or rotation components of the point.
        /// @param[in] p_part Placed mesh defining the nodal prefix of the RGC layout.
        /// @param[in,out] p_active Markers in full RGC order.
        void mark_dofs(const Part &p_part, std::vector<bool> &p_active) const override;
        /// Initializes this load using the placed assembly.
        /// @param[in] p_assembly Analysis supplying the mesh and reference coordinates.
        void initialize(const AssemblyAnalysis &p_assembly) override;
        /// Returns the constant signed residual at the affected reference-point components.
        /// @param[in] p_rgc Current redundant displacements and rotations.
        /// @param[in] p_tangent Requests the tangent, which has no entries for a constant load.
        /// @return Three residual entries and an empty tangent.
        EquilibriumContribution assemble_rgc(const Tensor &p_rgc, bool p_tangent = true) const override;
        /// Computes the negative work of the prescribed reference-point load.
        /// @param[in] p_rgc Current redundant displacements and rotations.
        /// @return Scalar load potential.
        Tensor potential_energy(const Tensor &p_rgc) const override;

      protected:
        /// Selects the first of the three affected components.
        /// @param[in] p_kind Kind of reference-point load.
        /// @param[in] p_reference Index of the selected reference point.
        /// @param[in] p_component Reference-point translation or rotation offset.
        /// @param[in] p_parameters Prescribed components in Cartesian order.
        ReferencePointLoad(LoadKind p_kind, int p_reference, int p_component, Tensor p_parameters);

      private:
        /// Records the selected target for export.
        /// @param[in,out] p_definition Numerical record receiving the target.
        void describe_target(Load &p_definition) const override;

        /// Finds the first RGC index affected by this load.
        /// @param[in] p_part Placed mesh defining the nodal prefix of the RGC layout.
        /// @return Start of the three affected coordinates.
        int64_t first_dof(const Part &p_part) const;

        int m_reference; ///< Selected reference-point index.
        int m_component;
        Tensor m_rgc_indices;
    };

    /// Applies a force to the translational coordinates of a reference point.
    class ConcentrateForce final : public ReferencePointLoad
    {
      public:
        /// Selects the reference-point translation components.
        /// @param[in] p_reference Index of the selected reference point.
        /// @param[in] p_force Prescribed force components.
        ConcentrateForce(int p_reference, Tensor p_force);
    };

    /// Applies a moment to the rotational coordinates of a reference point.
    class Moment final : public ReferencePointLoad
    {
      public:
        /// Selects the reference-point rotation components.
        /// @param[in] p_reference Index of the selected reference point.
        /// @param[in] p_moment Prescribed moment components.
        Moment(int p_reference, Tensor p_moment);
    };
} // namespace torchfea
