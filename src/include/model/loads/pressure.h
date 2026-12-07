#pragma once
#include "model/loads/base.h"

namespace torchfea
{
    /// Integrates a uniform scalar pressure over a named surface.
    class Pressure final : public ContinuousLoad
    {
      public:
        /// Stores the target surface and prescribed pressure.
        /// @param[in] p_instance Registered instance name.
        /// @param[in] p_surface Surface name on the instance's part.
        /// @param[in] p_magnitude Prescribed scalar pressure in a one-entry tensor.
        Pressure(std::string p_instance, std::string p_surface, Tensor p_magnitude);

        /// Checks that the selected surface belongs to the placed mesh.
        /// @param[in] p_part Placed mesh with named surfaces.
        /// @param[in] p_reference_count Number of reference points.
        void validate_target(const Part &p_part, size_t p_reference_count) const override;
        /// Marks the Cartesian DOFs of all faces in the loaded surface.
        /// @param[in] p_part Placed mesh with named surfaces.
        /// @param[in,out] p_active Markers in full RGC order.
        void mark_dofs(const Part &p_part, std::vector<bool> &p_active) const override;

        /// Initializes this load using the placed assembly.
        /// @param[in] p_assembly Analysis supplying the mesh and reference coordinates.
        void initialize(const AssemblyAnalysis &p_assembly) override;

        /// Evaluates the pressure residual and optional tangent on the displaced surface.
        /// @param[in] p_rgc Current redundant displacements and rotations.
        /// @param[in] p_tangent Requests the tangent with the residual.
        /// @return Indexed residual and optional COO tangent in the full RGC layout.
        EquilibriumContribution assemble_rgc(const Tensor &p_rgc, bool p_tangent = true) const override;
        /// Evaluates the pressure potential on the displaced surface.
        /// @param[in] p_rgc Current redundant displacements and rotations.
        /// @return Scalar oriented pressure potential.
        Tensor potential_energy(const Tensor &p_rgc) const override;

        /// Evaluates oriented face contributions per unit pressure.
        /// @param[in] p_positions Current Cartesian coordinates of shape [face, node, axis].
        /// @param[in] p_derivatives Requests the nodal residual.
        /// @param[in] p_tangent Requests the local tangent with the residual.
        /// @return Per-face energy and requested derivatives in node-major order.
        static NodalEvaluation evaluate_faces(const Tensor &p_positions, bool p_derivatives,
                                               bool p_tangent = true);

        /// Evaluates a named pressure's potential or its sparse derivatives in component-major order.
        /// @param[in] p_positions Current Cartesian coordinates in mesh order.
        /// @param[in] p_faces Zero-based face connectivity grouped by node count.
        /// @param[in] p_pressure Scalar pressure magnitude on the oriented faces.
        /// @param[in] p_offset First Cartesian DOF of the placement in the assembly.
        /// @param[in] p_order Derivative order from zero to two.
        /// @return Potential energy or alternating indices and values for the residual and tangent.
        static std::vector<Tensor> surface_response(const Tensor &p_positions, at::TensorList p_faces,
                                                   const Tensor &p_pressure, int64_t p_offset, int64_t p_order);

      private:
        /// Records the selected target for export.
        /// @param[in,out] p_definition Numerical record receiving the target.
        void describe_target(Load &p_definition) const override;

        struct FaceQuadrature
        {
            Tensor m_mapping; ///< Shape values and surface derivatives at each quadrature point.
            Tensor m_weights; ///< Oriented volume weights for each quadrature point.
        };

        struct FaceGroup
        {
            Tensor m_dofs; ///< RGC indices in [face, node, axis] order.
            Tensor m_reference_positions; ///< Reference coordinates in the same face order.
            FaceQuadrature m_quadrature; ///< Integration data for this face type.
        };

        std::string m_instance; ///< Registered instance name.
        std::string m_surface; ///< Loaded surface name.
        std::vector<FaceGroup> m_face_groups; ///< Initialized surface data grouped by face type.

        /// Prepares the shape mapping and integration weights for one face type.
        /// @param[in] p_face_width Number of nodes on each face.
        /// @param[in] p_device Device of the current Cartesian coordinates.
        /// @return Face quadrature, with undefined tensors for the analytic linear triangle.
        static FaceQuadrature prepare_quadrature(int64_t p_face_width, at::Device p_device);

        /// Evaluates the analytic oriented volume contribution of linear triangles.
        /// @param[in] p_positions Current Cartesian coordinates of shape [face, 3, 3].
        /// @param[in] p_derivatives Requests the nodal residual.
        /// @param[in] p_tangent Requests the tangent with the residual.
        /// @return Per-face contributions per unit pressure.
        static NodalEvaluation evaluate_triangles(const Tensor &p_positions, bool p_derivatives,
                                                   bool p_tangent);

        /// Evaluates oriented pressure contributions using the prepared face quadrature.
        /// @param[in] p_positions Current Cartesian coordinates of shape [face, node, axis].
        /// @param[in] p_quadrature Prepared shape mapping and weights for this face type.
        /// @param[in] p_derivatives Requests the nodal residual.
        /// @param[in] p_tangent Requests the tangent with the residual.
        /// @return Per-face contributions per unit pressure.
        static NodalEvaluation evaluate_faces(const Tensor &p_positions, const FaceQuadrature &p_quadrature,
                                               bool p_derivatives, bool p_tangent);
    };
} // namespace torchfea
