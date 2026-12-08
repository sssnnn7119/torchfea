#pragma once

#include <torch/types.h>

#include <array>
#include <memory>
#include <vector>

namespace torchfea::detail
{
    class TensorGraph;
}

namespace torchfea
{
    class Part;
    class SurfacePartReference;

    /// Surface connectivity, interpolation and quadrature on a part.
    class BaseSurface
    {
      public:
        /// Stores the surface node connectivity.
        ///
        /// @param[in] p_elems Zero-based node indices [element, local node].
        explicit BaseSurface(torch::Tensor p_elems);
        /// Releases a surface through its polymorphic base.
        virtual ~BaseSurface() = default;

        /// Returns connectivity in perimeter order.
        ///
        /// @return Face node rows ordered around the perimeter.
        virtual torch::Tensor surf_elems_circ() const;
        /// Returns triangles in the baseline winding order.
        ///
        /// @return Node rows making up each triangle in the surface triangulation.
        virtual torch::Tensor trimesh() const;

        /// Binds to the part and retains the node state needed by this surface.
        ///
        /// @param[in] p_part Part supplying the reference node coordinates.
        virtual void initialize(const Part &p_part);
        /// Returns shape values, gradients and Hessians in local coordinates.
        ///
        /// @param[in] p_local_coordinates Evaluation locations with two local surface coordinates in the
        ///     last axis.
        /// @return Shape values, first derivatives and second derivatives in local surface coordinates.
        std::array<torch::Tensor, 3> evaluate_shape_functions(const torch::Tensor &p_local_coordinates) const;
        /// Interpolates nodal positions at the surface integration points.
        ///
        /// @param[in] p_nodes Nodal coordinates [node, xyz].
        /// @return Interpolated xyz positions at the surface integration points.
        torch::Tensor gaussian_points_position(const torch::Tensor &p_nodes) const;
        /// Returns oriented, unnormalized area normals at the integration points.
        ///
        /// @param[in] p_nodes Nodal coordinates [node, xyz].
        /// @return Oriented area normals at the surface integration points.
        torch::Tensor get_gaussian_normal(const torch::Tensor &p_nodes) const;

        /// Detaches this object's tensor attributes for the solver cleanup traversal.
        ///
        /// @param[in,out] p_graph Traversal retaining object identities and shared storage.
        virtual void detach_tensor_attributes(detail::TensorGraph &p_graph);

        /// Zero-based node indices [element, local node].
        torch::Tensor m_elems;
        /// Number of nodes in one element.
        int64_t m_num_nodes_per_elem = 0;
        /// Number of quadrature points per element.
        int64_t m_num_gaussian = 0;
        /// Shape function values and derivatives evaluated at quadrature points.
        std::vector<torch::Tensor> m_shape_function_gaussian;
        /// Shape polynomial coefficients and their reference derivatives.
        std::vector<torch::Tensor> m_shape_function;
        /// Quadrature weights used for integration.
        torch::Tensor m_gaussian_weight;
        /// Reference surface area factor at each quadrature point and face.
        torch::Tensor m_det_Jacobian;

      protected:
        /// Reference to the part providing live nodal coordinates.
        std::shared_ptr<const SurfacePartReference> m_part;
        /// Evaluates the shape functions and reference surface Jacobian at quadrature points.
        ///
        /// @param[in] p_gauss_coordinates Quadrature locations in local surface coordinates.
        /// @param[in] p_nodes Nodal coordinates [node, xyz].
        void _pre_load_gaussian(const torch::Tensor &p_gauss_coordinates, const torch::Tensor &p_nodes);
        /// Differentiates coefficients along one surface coordinate.
        ///
        /// @param[in] p_shape_function Coefficients of the reference interpolation polynomials.
        /// @param[in] p_ind Zero-based reference coordinate axis of differentiation.
        /// @return Coefficients of the shape polynomials differentiated along the specified axis.
        torch::Tensor _shape_function_derivative(const torch::Tensor &p_shape_function, int p_ind) const;
    };
} // namespace torchfea
