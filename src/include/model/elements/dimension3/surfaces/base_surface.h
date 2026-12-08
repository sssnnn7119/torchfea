#pragma once

#include <torch/types.h>

#include <array>
#include <memory>
#include <vector>

namespace torchfea
{
    class Part;
    class SurfacePartReference;

    class BaseSurface
    {
      public:
        /// Stores the surface node connectivity.
        explicit BaseSurface(torch::Tensor p_elems);
        virtual ~BaseSurface() = default;

        /// Returns connectivity in perimeter order.
        virtual torch::Tensor surf_elems_circ() const;
        /// Returns triangles in the baseline winding order.
        virtual torch::Tensor trimesh() const;

        /// Binds to the part and retains the node state needed by this surface.
        virtual void initialize(const Part &p_part);
        /// Returns shape values, gradients and Hessians in local coordinates.
        std::array<torch::Tensor, 3> evaluate_shape_functions(const torch::Tensor &p_local_coordinates) const;
        /// Interpolates nodal positions at the surface integration points.
        torch::Tensor gaussian_points_position(const torch::Tensor &p_nodes) const;
        /// Returns oriented, unnormalized area normals at the integration points.
        torch::Tensor get_gaussian_normal(const torch::Tensor &p_nodes) const;

        torch::Tensor m_elems;
        int64_t m_num_nodes_per_elem = 0;
        int64_t m_num_gaussian = 0;
        std::vector<torch::Tensor> m_shape_function_gaussian;
        std::vector<torch::Tensor> m_shape_function;
        torch::Tensor m_gaussian_weight;
        torch::Tensor m_det_Jacobian;

      protected:
        std::shared_ptr<const SurfacePartReference> m_part;
        /// Evaluates the shape functions and reference surface Jacobian at quadrature points.
        void _pre_load_gaussian(const torch::Tensor &p_gauss_coordinates, const torch::Tensor &p_nodes);
        /// Differentiates coefficients along one surface coordinate.
        torch::Tensor _shape_function_derivative(const torch::Tensor &p_shape_function, int p_ind) const;
    };
} // namespace torchfea
