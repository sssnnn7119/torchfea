#pragma once

#include "model/elements/base.h"
#include "model/elements/dimension3/surfaces/surfaces.h"

namespace torchfea
{
    class Element_3D : public BaseElement
    {
      public:
        /// Initializes quadrature, shape derivatives and the sparse assembly maps.
        void initialize(const torch::Tensor &p_nodes) override;
        /// Interpolates nodal positions to each integration point.
        torch::Tensor get_gaussian_points(const torch::Tensor &p_nodes) const override;
        /// Evaluates F from nodal displacements.
        torch::Tensor get_deformation_gradient(const torch::Tensor &p_U) const;
        /// Accumulates the energy density of the assigned materials.
        torch::Tensor get_potential_energy_density(const torch::Tensor &p_U) const;
        /// Integrates strain energy in the element frame.
        torch::Tensor potential_Energy(const torch::Tensor &p_RGC,
                                       const torch::Tensor &p_rotation_matrix = {}) const override;
        /// Returns the sparse nodal forces and optionally the tangent stiffness.
        std::vector<torch::Tensor> structural_Force(const torch::Tensor &p_RGC,
                                                    const torch::Tensor &p_rotation_matrix = {},
                                                    bool p_if_onlyforce = false) const override;
        /// Accumulates material stress and tangent at the integration points.
        std::pair<torch::Tensor, torch::Tensor> components_Solid(const torch::Tensor &p_U) const;
        /// Returns the reference or deformed volume.
        torch::Tensor get_volumn(const torch::Tensor &p_U = {}) const;
        /// Marks the nodal degrees of freedom used by this block.
        torch::Tensor set_required_DoFs(torch::Tensor p_RGC_remain_index) const override;
        /// Returns exterior element rows grouped by local face number.
        std::vector<std::pair<torch::Tensor, int64_t>> extract_boundary_surface_set() const;

        /// Selects local faces of elements matching the supplied tags.
        SurfaceList extract_surface(int64_t p_surface_ind, const torch::Tensor &p_elems_ind) const;

        torch::Tensor m_shape_function_d2_gaussian;
        torch::Tensor m_shape_function_d1_gaussian;
        torch::Tensor m_shape_function_d0_gaussian;

      protected:
        /// Constructs a volume element with the concrete type's shared reference data.
        Element_3D(torch::Tensor p_elems_index, torch::Tensor p_elems, ElementClassData &p_cls);
        /// Implements Python's subclass initialization for the reference polynomial derivatives.
        static void init_subclass(ElementClassData &p_cls);

      private:
        torch::Tensor m_indices_matrix;
        torch::Tensor m_indices_force;
        torch::Tensor m_index_matrix_coalesce;
        torch::Tensor m_dNW;
        torch::Tensor m_dNdNW;

        /// Holds the class lock across base and derived initialization.
        Element_3D(torch::Tensor p_elems_index, torch::Tensor p_elems, ElementClassData &p_cls,
                   std::unique_lock<std::shared_mutex> p_lock);

        /// Precomputes spatial shape derivatives and integration weights.
        void _pre_load_gaussian(const torch::Tensor &p_nodes);
        /// Differentiates the reference polynomial coefficients along one coordinate.
        static torch::Tensor _shape_function_derivative(const torch::Tensor &p_shape_function, int p_ind);
        /// Evaluates the reference polynomial basis.
        torch::Tensor _get_interpolation_coordinates(const torch::Tensor &p_nodes) const;
        /// Contracts stress and constitutive tangent into element nodal derivatives.
        std::vector<torch::Tensor> _get_EpdUe_EpdUe2(const torch::Tensor &p_U,
                                                     bool p_if_onlyforce = false) const;
    };
} // namespace torchfea
