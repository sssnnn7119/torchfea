#pragma once
#include "model/loads/base.h"

namespace torchfea
{

    /// Stores a spring between two reference points.
    class Spring_RP_RP final : public BaseLoad
    {
      public:
        /// Stores the spring endpoints and prescribed properties.
        /// @param[in] p_reference Index of the first reference point.
        /// @param[in] p_second_reference Index of the second reference point.
        /// @param[in] p_parameters Stiffness and rest length.
        Spring_RP_RP(int p_reference, int p_second_reference, Tensor p_parameters);
        /// Identifies this spring for the assembly and its archive.
        /// @return Load kind of the spring.
        LoadKind kind() const override { return LoadKind::spring_rp_rp; }
        /// Copies this load for an independent analysis.
        /// @return Load with the same targets and parameter tensors.
        std::shared_ptr<BaseLoad> clone() const override { return std::make_shared<Spring_RP_RP>(*this); }
        /// Checks that the movable endpoints belong to the assembly.
        /// @param[in] p_part Placed mesh containing the point layout.
        /// @param[in] p_reference_count Number of registered reference points.
        void validate_target(const PlacedMesh &p_part, size_t p_reference_count) const override;
        /// Marks the translational components of the movable endpoints.
        /// @param[in] p_part Placed mesh defining the nodal prefix of RGC.
        /// @param[in,out] p_active Markers in full RGC order.
        void mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const override;
        /// Resolves the redundant indices and undeformed length.
        /// @param[in] p_assembly Analysis supplying reference-point geometry and coordinates.
        void initialize(const Assembly &p_assembly) override;

      private:
        int m_reference; ///< Reference-point index of the first endpoint.
        int m_second_reference; ///< Reference-point index of the movable second endpoint.
        int64_t m_rp_index1 = -1; ///< Redundant coordinate block of the first reference point.
        int64_t m_rp_index2 = -1; ///< Redundant coordinate block of the second reference point.
        Tensor m_idx_tr1; ///< Assembly indices of the first endpoint translations.
        Tensor m_idx_tr2; ///< Assembly indices of the second endpoint translations.
        Tensor m_reference_segment; ///< Undeformed segment or negative origin of the anchored spring.
        Tensor m_nominal_length; ///< Rest length when no value is prescribed.

        /// Collects the persistent fields of this load.
        /// @return Prescribed parameters and target fields keyed by name.
        Fields _serialize() const override;
        /// Forms the current vector from the first endpoint to the second.
        /// @param[in] p_RGC Redundant coordinate fields in assembly order.
        /// @return Cartesian segment between the endpoints.
        Tensor _segment(at::TensorList p_RGC) const;
        /// Resolves the current rest length.
        /// @return Prescribed length or the length of the undeformed segment.
        Tensor rest_length() const;
        /// Computes the applied force and optional tangent.
        /// @param[in] p_RGC Redundant coordinate fields in assembly order.
        /// @param[in] p_if_onlyforce Omits the tangent when true.
        /// @return Indexed forces followed by optional COO tangent indices and values.
        std::vector<Tensor> _get_stiffness(at::TensorList p_RGC, bool p_if_onlyforce) const override;
        /// Computes the negative of the spring's stored energy.
        /// @param[in] p_RGC Redundant coordinate fields in assembly order.
        /// @return Scalar load potential.
        Tensor _get_potential_energy(at::TensorList p_RGC) const override;
    };

    /// Stores a spring between a reference point and a fixed anchor.
    class Spring_RP_Point final : public BaseLoad
    {
      public:
        /// Stores the spring endpoints and prescribed properties.
        /// @param[in] p_reference Index of the first reference point.
        /// @param[in] p_parameters Stiffness and rest length followed by the anchor coordinates.
        Spring_RP_Point(int p_reference, Tensor p_parameters);
        /// Identifies this spring for the assembly and its archive.
        /// @return Load kind of the spring.
        LoadKind kind() const override { return LoadKind::spring_rp_point; }
        /// Copies this load for an independent analysis.
        /// @return Load with the same targets and parameter tensors.
        std::shared_ptr<BaseLoad> clone() const override { return std::make_shared<Spring_RP_Point>(*this); }
        /// Checks that the movable endpoints belong to the assembly.
        /// @param[in] p_part Placed mesh containing the point layout.
        /// @param[in] p_reference_count Number of registered reference points.
        void validate_target(const PlacedMesh &p_part, size_t p_reference_count) const override;
        /// Marks the translational components of the movable endpoints.
        /// @param[in] p_part Placed mesh defining the nodal prefix of RGC.
        /// @param[in,out] p_active Markers in full RGC order.
        void mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const override;
        /// Resolves the redundant indices and undeformed length.
        /// @param[in] p_assembly Analysis supplying reference-point geometry and coordinates.
        void initialize(const Assembly &p_assembly) override;

      private:
        int m_reference; ///< Reference-point index of the first endpoint.
        int64_t m_rp_index = -1; ///< Redundant coordinate block of the reference point.
        Tensor m_idx_tr; ///< Assembly indices of the movable endpoint translations.
        Tensor m_reference_segment; ///< Undeformed segment or negative origin of the anchored spring.
        Tensor m_nominal_length; ///< Rest length when no value is prescribed.

        /// Collects the persistent fields of this load.
        /// @return Prescribed parameters and target fields keyed by name.
        Fields _serialize() const override;
        /// Forms the current vector from the first endpoint to the second.
        /// @param[in] p_RGC Redundant coordinate fields in assembly order.
        /// @return Cartesian segment between the endpoints.
        Tensor _segment(at::TensorList p_RGC) const;
        /// Resolves the current rest length.
        /// @return Prescribed length or the length of the undeformed segment.
        Tensor rest_length() const;
        /// Computes the applied force and optional tangent.
        /// @param[in] p_RGC Redundant coordinate fields in assembly order.
        /// @param[in] p_if_onlyforce Omits the tangent when true.
        /// @return Indexed forces followed by optional COO tangent indices and values.
        std::vector<Tensor> _get_stiffness(at::TensorList p_RGC, bool p_if_onlyforce) const override;
        /// Computes the negative of the spring's stored energy.
        /// @param[in] p_RGC Redundant coordinate fields in assembly order.
        /// @return Scalar load potential.
        Tensor _get_potential_energy(at::TensorList p_RGC) const override;
    };
} // namespace torchfea
