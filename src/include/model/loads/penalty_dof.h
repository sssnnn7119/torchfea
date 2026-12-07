#pragma once
#include "model/loads/base.h"

namespace torchfea
{
    /// Adds a quadratic penalty to one redundant displacement or rotation.
    class PenaltyDoF final : public ContinuousLoad
    {
      public:
        /// Stores a penalty on an instance coordinate.
        /// @param[in] p_instance Name of the selected instance.
        /// @param[in] p_dof Local coordinate of the instance.
        /// @param[in] p_parameters Penalty stiffness and target value.
        PenaltyDoF(std::string p_instance, int64_t p_dof, Tensor p_parameters);
        /// Stores a penalty on a reference-point coordinate.
        /// @param[in] p_reference Index of the selected reference point.
        /// @param[in] p_dof Local coordinate of the reference point.
        /// @param[in] p_parameters Penalty stiffness and target value.
        PenaltyDoF(int p_reference, int64_t p_dof, Tensor p_parameters);

        /// Validates the selected object's local coordinate.
        /// @param[in] p_part Placed mesh containing the instance ranges.
        /// @param[in] p_reference_count Number of reference points.
        void validate_target(const Part &p_part, size_t p_reference_count) const override;
        /// Marks the penalized redundant coordinate.
        /// @param[in] p_part Placed mesh containing the instance ranges.
        /// @param[in,out] p_active Markers in full RGC order.
        void mark_dofs(const Part &p_part, std::vector<bool> &p_active) const override;
        /// Initializes this load using the placed assembly.
        /// @param[in] p_assembly Analysis supplying the mesh and reference coordinates.
        void initialize(const AssemblyAnalysis &p_assembly) override;
        /// Assembles the penalty residual and its scalar tangent.
        /// @param[in] p_rgc Current displacements and rotations in full RGC order.
        /// @param[in] p_tangent Requests the scalar derivative of the residual.
        /// @return Indexed residual and optional diagonal tangent entry.
        EquilibriumContribution assemble_rgc(const Tensor &p_rgc, bool p_tangent = true) const override;
        /// Computes the quadratic penalty energy.
        /// @param[in] p_rgc Current displacements and rotations in full RGC order.
        /// @return Scalar penalty potential.
        Tensor potential_energy(const Tensor &p_rgc) const override;

      private:
        /// Records the selected target for export.
        /// @param[in,out] p_definition Numerical record receiving the target.
        void describe_target(Load &p_definition) const override;

        /// Resolves the scalar coordinate within the placed mesh or reference-point layout.
        /// @param[in] p_part Placed mesh containing the instance ranges.
        /// @return Index into the full RGC vector.
        int64_t target_dof(const Part &p_part) const;

        std::string m_instance; ///< Selected instance name for a nodal penalty.
        int m_reference = -1; ///< Selected reference point, or -1 for a nodal penalty.
        int64_t m_local_dof; ///< Coordinate within the selected object.
        Tensor m_index; ///< Single index into the full RGC vector on the integration device.
    };
} // namespace torchfea
