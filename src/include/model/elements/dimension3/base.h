#pragma once
#include "model/elements/base.h"

namespace torchfea
{
    /// Integrates the material response of a three-dimensional solid element.
    class Element3D : public BaseElement
    {
      public:
        struct QuadratureGeometry
        {
            Tensor m_values, m_gradients, m_hessians, m_weights, m_weighted_gradients;
        };

        /// Pushes reference interpolation and integration data into physical space.
        /// @param[in] p_nodes Cartesian nodal coordinates in mesh order.
        /// @param[in] p_cells Cell connectivity in local node order.
        /// @param[in] p_values Shape function values at the integration points.
        /// @param[in] p_first Shape function gradients in natural coordinates.
        /// @param[in] p_second Shape function Hessians in natural coordinates.
        /// @param[in] p_weights Reference quadrature weights.
        /// @return Interpolation data and weights in the reference geometry.
        static QuadratureGeometry quadrature_geometry(const Tensor &p_nodes, const Tensor &p_cells,
                                                      const Tensor &p_values, const Tensor &p_first,
                                                      const Tensor &p_second, const Tensor &p_weights);
        /// Computes the deformation gradient from nodal displacements.
        /// @param[in] p_displacement Nodal displacements in mesh order.
        /// @param[in] p_cells Cell connectivity in local node order.
        /// @param[in] p_gradients Reference shape gradients at the integration points.
        /// @return Deformation gradient in quadrature and cell order.
        static Tensor deformation_gradient(const Tensor &p_displacement, const Tensor &p_cells,
                                           const Tensor &p_gradients);
        /// Integrates constitutive fields into local force and stiffness.
        /// @param[in] p_stress Transposed first Piola stress.
        /// @param[in] p_elasticity Consistent derivative of the stress.
        /// @param[in] p_gradients Reference shape gradients.
        /// @param[in] p_weighted Reference shape gradients multiplied by integration weights.
        /// @param[in] p_force_only Whether to omit the tangent.
        /// @return Local forces and, when requested, the local tangent.
        static std::vector<Tensor> integrate_response(const Tensor &p_stress, const Tensor &p_elasticity,
                                                      const Tensor &p_gradients, const Tensor &p_weighted,
                                                      bool p_force_only);
        /// Assembles the consistent vector mass matrix using the element scatter map.
        /// @param[in] p_values Shape function values at quadrature points.
        /// @param[in] p_weights Physical quadrature weights.
        /// @param[in] p_density Mass per unit reference volume.
        /// @param[in] p_scatter Sparse destination of each local mass entry.
        /// @param[in] p_size Number of entries in the assembled result.
        /// @param[in] p_rotation Optional rotation of the element coordinates.
        /// @return Mass values in the assembly's sparse storage order.
        static Tensor mass_matrix(const Tensor &p_values, const Tensor &p_weights, const Tensor &p_density,
                                  const Tensor &p_scatter, int64_t p_size,
                                  const std::optional<Tensor> &p_rotation);
        /// Computes reference or current volume over the element block.
        /// @param[in] p_weights Physical quadrature weights in the reference geometry.
        /// @param[in] p_gradient Optional deformation gradient at the quadrature points.
        /// @return Integrated volume in the requested configuration.
        static Tensor volume(const Tensor &p_weights, const std::optional<Tensor> &p_gradient);

        /// Computes the quadrature-weighted energy and requested nodal derivatives.
        /// @param[in] p_positions Current Cartesian coordinates [cell, node, axis].
        /// @param[in] p_first_cell First cell of this batch in the block.
        /// @param[in] p_derivatives Requests the cell residual.
        /// @param[in] p_tangent Requests the cell tangent when derivatives are enabled.
        /// @return Per-cell energy, residual and tangent in node-major order.
        CellResponse evaluate(const Tensor &p_positions, int64_t p_first_cell, bool p_derivatives,
                              bool p_tangent = true) const override;

      protected:
        /// Prepares reference shape gradients and integration volumes for a block.
        /// @param[in] p_cell Reference interpolation, quadrature and local faces.
        /// @param[in] p_block Connectivity and imported material parameters.
        /// @param[in] p_reference Undeformed Cartesian coordinates in mesh order.
        /// @param[in] p_region Optional material assignment for this block.
        Element3D(const ReferenceCell &p_cell, const ElementBlock &p_block, const Tensor &p_reference,
                  const std::optional<MaterialRegion> &p_region);

      private:
        /// Evaluates the constant-gradient path for a linear tetrahedron.
        /// @param[in] p_positions Current Cartesian coordinates [cell, node, axis].
        /// @param[in] p_first_cell First cell of this batch in the block.
        /// @param[in] p_derivatives Requests the cell residual.
        /// @param[in] p_tangent Requests the cell tangent when derivatives are enabled.
        /// @return Per-cell energy, residual and tangent in node-major order.
        CellResponse evaluate_constant_gradient(const Tensor &p_positions, int64_t p_first_cell,
                                                bool p_derivatives, bool p_tangent) const;

        Tensor m_reference_inverse, m_shape_gradient, m_volume;
    };
} // namespace torchfea
