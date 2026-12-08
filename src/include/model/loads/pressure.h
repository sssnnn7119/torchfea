#pragma once
#include "model/loads/base.h"

namespace torchfea
{
    /// Integrates a uniform scalar pressure over a named surface.
    class Pressure final : public ContinuousLoad
    {
        /// Stores oriented volume and its local derivatives for a batch of loaded faces.
        struct FaceEvaluation
        {
            Tensor m_energy;   ///< Oriented volume per face.
            Tensor m_residual; ///< First volume derivative in [face, row] order.
            Tensor m_tangent;  ///< Second volume derivative in [face, row, column] order.
        };

      public:
        /// Stores the target surface and prescribed pressure.
        /// @param[in] p_instance_name Registered instance name.
        /// @param[in] p_surface_set Surface name on the instance's part.
        /// @param[in] p_pressure Prescribed scalar pressure in a one-entry tensor.
        Pressure(std::string p_instance_name, std::string p_surface_set, Tensor p_pressure);

        /// Identifies this load when exported or queried through the C interface.
        /// @return Pressure load kind.
        LoadKind kind() const override { return LoadKind::pressure; }
        /// Copies this load for an independent analysis.
        /// @return Load with the same targets and parameter tensors.
        std::shared_ptr<BaseLoad> clone() const override { return std::make_shared<Pressure>(*this); }

        /// Checks that the selected surface belongs to the placed mesh.
        /// @param[in] p_part Placed mesh with named surfaces.
        /// @param[in] p_reference_count Number of reference points.
        void validate_target(const PlacedMesh &p_part, size_t p_reference_count) const override;
        /// Marks the Cartesian DOFs of all faces in the loaded surface.
        /// @param[in] p_part Placed mesh with named surfaces.
        /// @param[in,out] p_active Markers in full RGC order.
        void mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const override;

        /// Initializes this load using the placed assembly.
        /// @param[in] p_assembly Analysis supplying the mesh and reference coordinates.
        void initialize(const Assembly &p_assembly) override;

        /// Evaluates the pressure residual and optional tangent on the displaced surface.
        /// @param[in] p_RGC Current redundant displacements and rotations.
        /// @param[in] p_if_onlyforce Omits the tangent when true.
        /// @return Indexed residual and optional COO tangent in the full RGC layout.
        std::vector<Tensor> _get_stiffness(at::TensorList p_RGC, bool p_if_onlyforce) const override;
        /// Evaluates the pressure potential on the displaced surface.
        /// @param[in] p_RGC Current redundant displacements and rotations.
        /// @return Scalar oriented pressure potential.
        Tensor _get_potential_energy(at::TensorList p_RGC) const override;

        /// Evaluates oriented face contributions per unit pressure.
        /// @param[in] p_positions Current Cartesian coordinates of shape [face, node, axis].
        /// @param[in] p_derivatives Requests the nodal residual.
        /// @param[in] p_tangent Requests the local tangent with the residual.
        /// @return Per-face energy and requested derivatives in node-major order.
        static FaceEvaluation evaluate_faces(const Tensor &p_positions, bool p_derivatives,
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
            Tensor m_mapping; ///< Shape values and surface derivatives at each quadrature point.
            Tensor m_weights; ///< Oriented volume weights for each quadrature point.
        };

        struct FaceGroup
        {
            Tensor m_dofs; ///< RGC indices in [face, node, axis] order.
            Tensor m_reference_positions; ///< Reference coordinates in the same face order.
            FaceQuadrature m_quadrature; ///< Integration data for this face type.
        };

        std::string m_instance_name; ///< Registered instance name.
        std::string m_surface_set; ///< Loaded surface name.
        std::vector<FaceGroup> m_surface_element; ///< Initialized surface data grouped by face type.
        Tensor m_Vdot_indices; ///< Assembly RGC indices of the pressure forces.
        int64_t m_load_index = -1; ///< Coordinate block for the loaded instance.
        int64_t m_instance_start = -1; ///< First flattened RGC coordinate of the loaded instance.

        /// Collects the persistent fields of this load.
        /// @return Prescribed parameters and target fields keyed by name.
        Fields _serialize() const override;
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
        static FaceEvaluation evaluate_triangles(const Tensor &p_positions, bool p_derivatives,
                                                 bool p_tangent);

        /// Evaluates oriented pressure contributions using the prepared face quadrature.
        /// @param[in] p_positions Current Cartesian coordinates of shape [face, node, axis].
        /// @param[in] p_quadrature Prepared shape mapping and weights for this face type.
        /// @param[in] p_derivatives Requests the nodal residual.
        /// @param[in] p_tangent Requests the tangent with the residual.
        /// @return Per-face contributions per unit pressure.
        static FaceEvaluation evaluate_faces(const Tensor &p_positions, const FaceQuadrature &p_quadrature,
                                             bool p_derivatives, bool p_tangent);
    };
} // namespace torchfea
