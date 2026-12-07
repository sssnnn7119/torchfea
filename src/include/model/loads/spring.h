#pragma once
#include "model/loads/base.h"

namespace torchfea
{
    /// Connects a reference point to another reference point or a fixed spatial anchor.
    class Spring final : public BaseLoad
    {
      public:
        /// Stores a spring between two reference points.
        /// @param[in] p_first First reference-point index.
        /// @param[in] p_second Second reference-point index.
        /// @param[in] p_parameters Prescribed axial stiffness and rest length.
        Spring(int p_first, int p_second, Tensor p_parameters);
        /// Stores a spring to a fixed Cartesian anchor.
        /// @param[in] p_first Reference-point index of the movable endpoint.
        /// @param[in] p_parameters Axial properties followed by the fixed anchor coordinates.
        Spring(int p_first, Tensor p_parameters);
        /// Validates the reference points and spring properties.
        /// @param[in] p_part Placed mesh hosting the spring.
        /// @param[in] p_reference_count Number of reference points.
        void validate_target(const Part &p_part, size_t p_reference_count) const override;
        /// Marks the translational components of the spring's movable endpoints.
        /// @param[in] p_part Placed mesh defining the nodal prefix of the RGC layout.
        /// @param[in,out] p_active Markers in full RGC order.
        void mark_dofs(const Part &p_part, std::vector<bool> &p_active) const override;
        /// Initializes this load using the placed assembly.
        /// @param[in] p_assembly Analysis supplying the mesh and reference coordinates.
        void initialize(const AssemblyAnalysis &p_assembly) override;
        /// Assembles the axial residual and consistent tangent between the movable endpoints.
        /// @param[in] p_rgc Current displacements and rotations in full RGC order.
        /// @param[in] p_tangent Requests the consistent derivative in COO format.
        /// @return Signed residuals and optional tangent of the movable endpoints.
        EquilibriumContribution assemble_rgc(const Tensor &p_rgc, bool p_tangent = true) const override;
        /// Computes stored energy from the current axial extension.
        /// @param[in] p_rgc Current displacements and rotations in full RGC order.
        /// @return Scalar elastic energy of the spring.
        Tensor potential_energy(const Tensor &p_rgc) const override;

      private:
        /// Records the selected target for export.
        /// @param[in,out] p_definition Numerical record receiving the target.
        void describe_target(Load &p_definition) const override;

        /// Finds the translation triplet of the selected reference point.
        /// @param[in] p_part Placed mesh defining the nodal prefix of the RGC layout.
        /// @param[in] p_reference Index of the reference point in assembly order.
        /// @return First index of the triplet in full RGC order.
        static int64_t first_dof(const Part &p_part, int p_reference);
        /// Forms the current vector from the first to the second endpoint.
        /// @param[in] p_rgc Current displacements and rotations in full RGC order.
        /// @return Three Cartesian components of the current segment.
        Tensor segment(const Tensor &p_rgc) const;
        /// Resolves the prescribed or undeformed rest length.
        /// @return Scalar rest length of the spring.
        Tensor rest_length() const;

        int m_first_reference; ///< First movable endpoint in reference-point order.
        int m_second_reference = -1; ///< Second movable endpoint, or -1 for a fixed anchor.
        Tensor m_indices; ///< Full RGC indices of the movable endpoint translations.
        Tensor m_reference_segment; ///< Initial segment for two points, or negative origin for a fixed anchor.
        Tensor m_nominal_length; ///< Undeformed length used when the model omits a rest length.
    };
} // namespace torchfea
