#pragma once
#include "model/elements/reference_cell.h"
#include <functional>

namespace torchfea
{
    class ContactBase;

    /// Shares reference interpolation operations across the supported surface element types.
    class BaseSurface
    {
        friend class ContactBase;

      public:
        /// Prepares connectivity and reference area weights for the placed surface.
        /// @param[in] p_elems Local node indices in surface element order.
        /// @param[in] p_nodes Undeformed coordinates of the parent mesh.
        void initialize(Tensor p_elems, const Tensor &p_nodes);
        /// Evaluates Cartesian positions at the surface's quadrature points.
        /// @param[in] p_nodes Current parent-mesh coordinates.
        /// @return Cartesian positions in quadrature and element order.
        Tensor gaussian_points_position(const Tensor &p_nodes) const;
        /// Evaluates oriented area-weighted normals at the quadrature points.
        /// @param[in] p_nodes Current parent-mesh coordinates.
        /// @return Normal vectors in quadrature and element order.
        Tensor get_gaussian_normal(const Tensor &p_nodes) const;
        /// Returns the reference interpolation and integration rule of this surface.
        /// @return Immutable rule in local node order.
        const ReferenceCell &reference() const;
        /// Evaluates the shape functions and their first derivatives at the quadrature points.
        /// @return Values [quadrature, node] and gradients [quadrature, natural axis, node].
        std::pair<Tensor, Tensor> shape_functions() const;
        /// Computes the area Jacobian at each quadrature point of a mesh surface.
        /// @param[in] p_nodes Cartesian nodal positions.
        /// @param[in] p_cells Zero-based connectivity in local node order.
        /// @param[in] p_gradients Natural-coordinate shape function gradients.
        /// @return Area Jacobians in quadrature and cell order.
        static Tensor area_jacobian(const Tensor &p_nodes, const Tensor &p_cells, const Tensor &p_gradients);
        /// Computes oriented area-weighted normal vectors at each quadrature point.
        /// @param[in] p_nodes Cartesian nodal positions.
        /// @param[in] p_cells Zero-based connectivity in local node order.
        /// @param[in] p_gradient Natural-coordinate shape gradients.
        /// @return Surface normal vectors in quadrature and cell order.
        static Tensor area_normals(const Tensor &p_nodes, const Tensor &p_cells, const Tensor &p_gradient);

      protected:
        /// Binds a surface type to its program-lifetime reference rule.
        /// @param[in] p_rule Reference interpolation and quadrature.
        explicit BaseSurface(const ReferenceCell &p_rule);

      private:
        Tensor m_elems; ///< Local node indices of the integration faces.
        std::pair<Tensor, Tensor> m_shape_function_gaussian; ///< Shape values and first derivatives.
        Tensor m_gaussian_weight; ///< Quadrature weights in reference order.
        Tensor m_det_Jacobian; ///< Reference area Jacobian in quadrature and element order.
        std::reference_wrapper<const ReferenceCell> m_rule;
    };

    /// Finds a surface type by its registered element name.
    /// @param[in] p_name T3, T6, Q4 or Q8.
    /// @return Program-lifetime surface element type.
    const BaseSurface &reference_surface(const std::string &p_name);
} // namespace torchfea
