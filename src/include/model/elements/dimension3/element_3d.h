#pragma once

#include "model/elements/base.h"
#include "model/elements/dimension3/surfaces/surfaces.h"

#include <memory>
#include <utility>
#include <vector>

namespace torchfea
{
    /// Volume element integrating constitutive responses over a solid mesh block.
    class Element3D : public BaseElement
    {
      public:
        /// Stable Python-compatible name used by model archives.
        static constexpr auto m_archive_name = archive_name(BaseElement::m_archive_name, "Element_3D");

        /// Initializes quadrature, shape derivatives and the sparse assembly maps.
        ///
        /// @param[in] p_nodes Nodal coordinates [node, xyz]. Rebuilt geometry tensors use the same
        ///     device and dtype, retaining the coordinates' autograd history.
        void initialize(const torch::Tensor &p_nodes) override;
        /// Interpolates nodal positions to each integration point.
        ///
        /// @param[in] p_nodes Nodal coordinates [node, xyz].
        /// @return Interpolated Cartesian positions at integration points, on the input device and
        ///     dtype and retaining the coordinates' autograd history.
        torch::Tensor get_gaussian_points(const torch::Tensor &p_nodes) const override;
        /// Evaluates F from nodal displacements.
        ///
        /// @param[in] p_U Nodal displacement tensor [node, xyz].
        /// @return Deformation gradients [quadrature point, element, 3, 3].
        torch::Tensor get_deformation_gradient(const torch::Tensor &p_U) const;
        /// Evaluates first Piola-Kirchhoff stress in the part's reference frame.
        ///
        /// @param[in] p_U Local nodal displacements [node, xyz], excluding instance placement.
        /// @return P [quadrature_point, element, spatial_axis, reference_axis], retaining its graph.
        torch::Tensor get_first_piola_stress(const torch::Tensor &p_U) const;
        /// Evaluates Cauchy stress in the part's reference frame.
        ///
        /// @param[in] p_U Local nodal displacements [node, xyz], excluding instance placement.
        /// @return Sigma [quadrature_point, element, 3, 3], retaining its autograd history.
        /// @throws std::invalid_argument If any deformation gradient has nonpositive determinant.
        torch::Tensor get_cauchy_stress(const torch::Tensor &p_U) const;
        /// Accumulates the energy density of the assigned materials.
        ///
        /// @param[in] p_U Nodal displacement tensor [node, xyz].
        /// @return Stored energy per unit reference volume at each integration point and element.
        torch::Tensor get_potential_energy_density(const torch::Tensor &p_U) const;
        /// Integrates strain energy in the element frame.
        ///
        /// @param[in] p_RGC Instance nodal displacement coordinates, with xyz components in the last
        ///     dimension.
        /// @param[in] p_rotation_matrix Optional [3, 3] rotation of the instance frame.
        /// @return Total stored strain energy of the element block.
        torch::Tensor potential_Energy(const torch::Tensor &p_RGC,
                                       const torch::Tensor &p_rotation_matrix = {}) const override;
        /// Returns the sparse nodal forces and optionally the tangent stiffness.
        ///
        /// @param[in] p_RGC Instance nodal displacement coordinates, with xyz components in the last
        ///     dimension.
        /// @param[in] p_rotation_matrix Optional [3, 3] rotation of the instance frame.
        /// @param[in] p_if_onlyforce When true, omit the tangent stiffness entries.
        /// @return Force indices and values, followed by COO stiffness indices and values when
        ///     requested.
        std::vector<torch::Tensor> structural_Force(const torch::Tensor &p_RGC,
                                                    const torch::Tensor &p_rotation_matrix = {},
                                                    bool p_if_onlyforce = false) const override;
        /// Accumulates material stress and tangent at the integration points.
        ///
        /// @param[in] p_U Nodal displacement tensor [node, xyz].
        /// @return Transposed first Piola stress s and tangent C at the integration points.
        std::pair<torch::Tensor, torch::Tensor> components_Solid(const torch::Tensor &p_U) const;
        /// Returns the reference or deformed volume.
        ///
        /// @param[in] p_U Nodal displacement tensor [node, xyz]. Omit to integrate the reference volume.
        /// @return Total reference volume, or current volume when displacements are supplied.
        torch::Tensor get_volumn(const torch::Tensor &p_U = {}) const;
        /// Marks the nodal degrees of freedom used by this block.
        ///
        /// @param[in,out] p_RGC_remain_index Boolean mask of nodal degrees of freedom to retain.
        /// @return The supplied mask after marking the degrees of freedom used by this block.
        torch::Tensor set_required_DoFs(torch::Tensor p_RGC_remain_index) const override;
        /// Returns exterior element rows grouped by local face number.
        ///
        /// @return Pairs of local element rows and zero-based local face numbers.
        std::vector<std::pair<torch::Tensor, int64_t>> extract_boundary_surface_set() const;

        /// Selects local faces of elements matching the supplied tags.
        ///
        /// @param[in] p_surface_ind Zero-based local face number.
        /// @param[in] p_elems_ind Element tags whose faces are requested.
        /// @return Surface blocks containing the selected faces in connectivity order.
        std::vector<std::shared_ptr<BaseSurface>> extract_surface(int64_t p_surface_ind,
                                                                  const torch::Tensor &p_elems_ind) const;

        /// Detaches this object's tensor attributes for the solver cleanup traversal.
        ///
        /// @param[in,out] p_graph Traversal retaining object identities and shared storage.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

        /// Second shape derivatives at quadrature points.
        torch::Tensor m_shape_function_d2_gaussian;
        /// Spatial shape gradients at quadrature points.
        torch::Tensor m_shape_function_d1_gaussian;
        /// Shape function values at quadrature points.
        torch::Tensor m_shape_function_d0_gaussian;

      protected:
        /// Constructs a volume element with the concrete type's shared reference data.
        ///
        /// @param[in] p_elems_index Element tags in connectivity row order.
        /// @param[in] p_elems Zero-based node indices [element, local node].
        /// @param[in,out] p_cls Reference data shared by blocks of this concrete element type.
        Element3D(torch::Tensor p_elems_index, torch::Tensor p_elems, ElementClassData &p_cls);
        /// Implements Python's subclass initialization for the reference polynomial derivatives.
        ///
        /// @param[in,out] p_cls Reference data shared by blocks of this concrete element type.
        static void init_subclass(ElementClassData &p_cls);

      private:
        /// Coalesced COO row and column indices of the element stiffness.
        torch::Tensor m_indices_matrix;
        /// Flattened nodal degree indices of the element force.
        torch::Tensor m_indices_force;
        /// Map from uncoalesced stiffness entries to coalesced COO positions.
        torch::Tensor m_index_matrix_coalesce;
        /// Spatial derivatives of the shape functions times their integration weights.
        torch::Tensor m_dNW;
        /// Storage for weighted products of shape gradients.
        torch::Tensor m_dNdNW;

        /// Holds the class lock across base and derived initialization.
        ///
        /// @param[in] p_elems_index Element tags in connectivity row order.
        /// @param[in] p_elems Zero-based node indices [element, local node].
        /// @param[in,out] p_cls Reference data shared by blocks of this concrete element type.
        /// @param[in] p_lock Exclusive lock on the shared reference element during construction.
        Element3D(torch::Tensor p_elems_index, torch::Tensor p_elems, ElementClassData &p_cls,
                   std::unique_lock<std::shared_mutex> p_lock);

        /// Precomputes spatial shape derivatives and integration weights.
        ///
        /// @param[in] p_nodes Nodal coordinates [node, xyz].
        void _pre_load_gaussian(const torch::Tensor &p_nodes);
        /// Builds the force indices, sorted stiffness coordinates and local-to-global scatter map.
        ///
        /// @param[in] p_nodes Nodal coordinates defining the global node count and destination device.
        void _initialize_assembly_indices(const torch::Tensor &p_nodes);
        /// Differentiates the reference polynomial coefficients along one coordinate.
        ///
        /// @param[in] p_shape_function Coefficients of the reference interpolation polynomials.
        /// @param[in] p_ind Zero-based reference coordinate axis of differentiation.
        /// @return Coefficients of the shape polynomials differentiated along the specified axis.
        static torch::Tensor _shape_function_derivative(const torch::Tensor &p_shape_function, int p_ind);
        /// Evaluates the reference polynomial basis.
        ///
        /// @param[in] p_nodes Points in local reference coordinates.
        /// @return Polynomial basis evaluated at the supplied local coordinates.
        torch::Tensor _get_interpolation_coordinates(const torch::Tensor &p_nodes) const;
        /// Contracts stress and constitutive tangent into element nodal derivatives.
        ///
        /// @param[in] p_U Nodal displacement tensor [node, xyz].
        /// @param[in] p_if_onlyforce When true, omit the tangent stiffness entries.
        /// @return Element nodal force Relement, followed by its tangent Ka_element when requested.
        std::vector<torch::Tensor> _get_EpdUe_EpdUe2(const torch::Tensor &p_U,
                                                     bool p_if_onlyforce = false) const;
    };
} // namespace torchfea
