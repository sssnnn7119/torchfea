#pragma once
#include "model/elements/reference_cell.h"

namespace torchfea
{
    /// Shares reference interpolation operations across the supported surface element types.
    class BaseSurface
    {
      public:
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
        const ReferenceCell &m_rule;
    };

    /// Finds a surface type by its registered element name.
    /// @param[in] p_name T3, T6, Q4 or Q8.
    /// @return Program-lifetime surface element type.
    const BaseSurface &reference_surface(const std::string &p_name);
} // namespace torchfea
