#pragma once
#include "model/loads/base.h"

namespace torchfea
{
    /// Applies a prescribed moment to a reference point.
    class Moment final : public ContinuousLoad
    {
      public:
        /// Stores the reference point and prescribed components.
        /// @param[in] reference Reference-point index in assembly order.
        /// @param[in] moment Three prescribed components in Cartesian order.
        Moment(int reference, Tensor moment);
        /// Identifies this load for the assembly and its archive.
        /// @return Load kind of this object.
        LoadKind kind() const override { return LoadKind::moment; }
        /// Copies this load for an independent analysis.
        /// @return Load with the same targets and parameter tensors.
        std::shared_ptr<BaseLoad> clone() const override { return std::make_shared<Moment>(*this); }
        /// Checks that the reference point belongs to the assembly.
        /// @param[in] p_part Placed mesh.
        /// @param[in] p_reference_count Number of registered reference points.
        void validate_target(const PlacedMesh &p_part, size_t p_reference_count) const override;
        /// Marks the three affected reference-point components.
        /// @param[in] p_part Placed mesh defining the nodal prefix of RGC.
        /// @param[in,out] p_active Markers in full RGC order.
        void mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const override;
        /// Resolves the point's redundant coordinate indices.
        /// @param[in] assembly Analysis owning the RGC layout.
        void initialize(const Assembly &assembly) override;

      private:
        int m_reference; ///< Reference-point index in the assembly.
        int64_t rp_index = -1; ///< Index of the point's redundant coordinate field.

        /// Collects the persistent fields of this load.
        /// @return Prescribed parameters and target fields keyed by name.
        Fields _serialize() const override;
        /// Returns the applied components on the selected reference point.
        /// @param[in] RGC Redundant coordinate fields in assembly order.
        /// @param[in] if_onlyforce Omits the empty tangent when true.
        /// @return Indexed force components and optional empty tangent.
        std::vector<Tensor> _get_stiffness(at::TensorList RGC, bool if_onlyforce) const override;
        /// Computes the work of the applied moment.
        /// @param[in] RGC Redundant coordinate fields in assembly order.
        /// @return Scalar work of the load.
        Tensor _get_potential_energy(at::TensorList RGC) const override;
    };
} // namespace torchfea
