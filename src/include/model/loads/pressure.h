#pragma once
#include "model/loads/base.h"

namespace torchfea
{
    /// Integrates a uniform scalar pressure over a named surface.
    class Pressure final : public BaseLoad
    {
      public:
        /// Returns the number of independent pressure parameters.
        size_t parameter_count() const override;
        /// Checks that the selected surface belongs to the placed mesh.
        /// @param[in] p_load The load's stored definition.
        /// @param[in] p_part Placed mesh with named surfaces.
        /// @param[in] p_reference_count Number of reference points.
        void validate_target(const Load &p_load, const Part &p_part, size_t p_reference_count) const override;
        /// Marks the nodes of all face types in the loaded surface.
        /// @param[in] p_load The load's stored definition.
        /// @param[in] p_part Placed mesh with named surfaces.
        /// @param[in,out] p_active Markers in global node order.
        void mark_nodes(const Load &p_load, const Part &p_part, std::vector<bool> &p_active) const override;

        /// Initializes connectivity and quadrature for each face type on the loaded surface.
        /// @param[in] p_load The load's stored definition.
        /// @param[in] p_part Placed mesh with named surfaces.
        /// @param[in] p_reference Undeformed Cartesian coordinates supplying the execution device.
        void initialize(const Load &p_load, const Part &p_part, const Tensor &p_reference) override;

        /// Evaluates the pressure potential on a batch of faces from the same connectivity group.
        /// @param[in] p_positions Current coordinates in [face, node, axis] order.
        /// @param[in] p_group Index of the face connectivity group.
        /// @param[in] p_first_cell First face in the batch within the group.
        /// @param[in] p_parameters Single scalar pressure magnitude.
        /// @param[in] p_derivatives Requests the nodal residual.
        /// @param[in] p_tangent Requests the local tangent with the residual.
        /// @return Per-face energy and requested derivatives in node-major order.
        EnergyEvaluation evaluate(const Tensor &p_positions, size_t p_group, int64_t p_first_cell,
                                  const Tensor &p_parameters, bool p_derivatives, bool p_tangent) const override;

        /// Evaluates oriented face contributions per unit pressure.
        /// @param[in] p_positions Current Cartesian coordinates of shape [face, node, axis].
        /// @param[in] p_derivatives Requests the nodal residual.
        /// @param[in] p_tangent Requests the local tangent with the residual.
        /// @return Per-face energy and requested derivatives in node-major order.
        static EnergyEvaluation evaluate_faces(const Tensor &p_positions, bool p_derivatives,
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
        struct FaceQuadrature
        {
            Tensor m_mapping;
            Tensor m_weights;
        };

        /// Stores the quadrature in the same order as the face connectivity groups.
        std::vector<FaceQuadrature> m_quadrature;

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
        static EnergyEvaluation evaluate_triangles(const Tensor &p_positions, bool p_derivatives,
                                                   bool p_tangent);

        /// Evaluates oriented pressure contributions using the prepared face quadrature.
        /// @param[in] p_positions Current Cartesian coordinates of shape [face, node, axis].
        /// @param[in] p_quadrature Prepared shape mapping and weights for this face type.
        /// @param[in] p_derivatives Requests the nodal residual.
        /// @param[in] p_tangent Requests the tangent with the residual.
        /// @return Per-face contributions per unit pressure.
        static EnergyEvaluation evaluate_faces(const Tensor &p_positions, const FaceQuadrature &p_quadrature,
                                               bool p_derivatives, bool p_tangent);
    };
} // namespace torchfea
