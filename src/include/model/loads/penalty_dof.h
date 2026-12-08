#pragma once
#include "model/loads/base.h"

namespace torchfea
{
    /// Adds a quadratic penalty to one redundant displacement or rotation.
    class Penalty_DoF final : public ContinuousLoad
    {
      public:
        /// Stores a penalty on an instance coordinate.
        /// @param[in] p_instance_name Name of the selected instance.
        /// @param[in] p_dof Local coordinate of the instance.
        /// @param[in] p_parameters Penalty stiffness and target value.
        Penalty_DoF(std::string p_instance_name, int64_t p_dof, Tensor p_parameters);
        /// Stores a penalty on a reference-point coordinate.
        /// @param[in] p_reference Index of the selected reference point.
        /// @param[in] p_dof Local coordinate of the reference point.
        /// @param[in] p_parameters Penalty stiffness and target value.
        Penalty_DoF(int p_reference, int64_t p_dof, Tensor p_parameters);

        /// Identifies this load when exported or queried through the C interface.
        /// @return Penalty load kind for either target type.
        LoadKind kind() const override { return LoadKind::penalty_dof; }
        /// Copies this load for an independent analysis.
        /// @return Load with the same targets and parameter tensors.
        std::shared_ptr<BaseLoad> clone() const override { return std::make_shared<Penalty_DoF>(*this); }

        /// Validates the selected object's local coordinate.
        /// @param[in] p_part Placed mesh containing the instance ranges.
        /// @param[in] p_reference_count Number of reference points.
        void validate_target(const PlacedMesh &p_part, size_t p_reference_count) const override;
        /// Marks the penalized redundant coordinate.
        /// @param[in] p_part Placed mesh containing the instance ranges.
        /// @param[in,out] p_active Markers in full RGC order.
        void mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const override;
        /// Initializes this load using the placed assembly.
        /// @param[in] p_assembly Analysis supplying the mesh and reference coordinates.
        void initialize(const Assembly &p_assembly) override;
        /// Assembles the penalty residual and its scalar tangent.
        /// @param[in] p_RGC Current displacements and rotations in full RGC order.
        /// @param[in] p_if_onlyforce Omits the tangent when true.
        /// @return Indexed residual and optional diagonal tangent entry.
        std::vector<Tensor> _get_stiffness(at::TensorList p_RGC, bool p_if_onlyforce) const override;
        /// Computes the quadratic penalty energy.
        /// @param[in] p_RGC Current displacements and rotations in full RGC order.
        /// @return Scalar penalty potential.
        Tensor _get_potential_energy(at::TensorList p_RGC) const override;

      private:
        std::string m_instance_name; ///< Selected instance name for a nodal penalty.
        int m_reference = -1; ///< Selected reference point, or -1 for a nodal penalty.
        int64_t m_local_dof; ///< Coordinate within the selected object.
        int64_t m_rgc_list_index = -1; ///< Redundant coordinate block of the selected target.

        /// Collects the persistent fields of this load.
        /// @return Prescribed parameters and target fields keyed by name.
        Fields _serialize() const override;

        /// Resolves the scalar coordinate within the placed mesh or reference-point layout.
        /// @param[in] p_part Placed mesh containing the instance ranges.
        /// @return Index into the full RGC vector.
        int64_t target_dof(const PlacedMesh &p_part) const;
        /// Reads the selected scalar from the object's redundant coordinate field.
        /// @param[in] p_RGC Redundant coordinates in assembly order.
        /// @return The selected coordinate as a one-entry tensor.
        Tensor _get_s_now(at::TensorList p_RGC) const;
    };
} // namespace torchfea
