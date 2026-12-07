#pragma once
#include "model/elements/base.h"

namespace torchfea
{
    class DefinitionFields;
    /// Integrates the material response of a three-dimensional solid element.
    class Element_3D : public BaseElement
    {
      public:
        /// Prepares reference geometry, quadrature and the constitutive model for this block.
        /// @param[in] p_block Connectivity and imported material parameters.
        /// @param[in] p_nodes Undeformed Cartesian coordinates in mesh order.
        /// @param[in] p_region Optional material assignment for this block.
        /// @param[in] p_with_tangent Whether to prepare the sparse second-derivative indices.
        void initialize(const ElementBlock &p_block, const Tensor &p_nodes,
                        const std::optional<MaterialRegion> &p_region = {}, bool p_with_tangent = true) override;

        /// Computes the quadrature-weighted energy and requested nodal derivatives.
        /// @param[in] p_positions Current Cartesian coordinates [cell, node, axis].
        /// @param[in] p_first_cell First cell of this batch in the block.
        /// @param[in] p_derivatives Requests the cell residual.
        /// @param[in] p_tangent Requests the cell tangent when derivatives are enabled.
        /// @return Per-cell energy, residual and tangent in node-major order.
        CellEvaluation evaluate(const Tensor &p_positions, int64_t p_first_cell, bool p_derivatives,
                                bool p_tangent = true) const override;

        /// Prepares the editable block's reference quadrature and sparse assembly indices.
        /// @param[in,out] p_element Block receiving the geometry tensors and local-to-sparse maps.
        /// @param[in] p_nodes Undeformed local coordinates of shape [node_count, 3].
        static void prepare_definition(DefinitionFields &p_element, const Tensor &p_nodes);

      protected:
        /// Binds the reference rule supplied by the concrete element.
        /// @param[in] p_cell Reference interpolation, quadrature and local faces.
        explicit Element_3D(const ReferenceCell &p_cell);

      private:
        /// Evaluates the constant-gradient path for a linear tetrahedron.
        /// @param[in] p_positions Current Cartesian coordinates [cell, node, axis].
        /// @param[in] p_first_cell First cell of this batch in the block.
        /// @param[in] p_derivatives Requests the cell residual.
        /// @param[in] p_tangent Requests the cell tangent when derivatives are enabled.
        /// @return Per-cell energy, residual and tangent in node-major order.
        CellEvaluation evaluate_constant_gradient(const Tensor &p_positions, int64_t p_first_cell,
                                                  bool p_derivatives, bool p_tangent) const;

        struct DefinitionIndices
        {
            Tensor m_force_indices;
            Tensor m_matrix_indices;
            Tensor m_coalesce_indices;
        };

        /// Builds sparse indices in component-major order for the editable block's response.
        /// @param[in] p_cells Zero-based local connectivity of shape [cell_count, nodes_per_cell].
        /// @return Flattened force rows, unique COO matrix coordinates and the coalescing map.
        static DefinitionIndices definition_indices(const Tensor &p_cells);

        struct ReferenceGeometry
        {
            Tensor m_nodes, m_inverse, m_shape_gradient, m_volume;
        };

        const ReferenceCell &m_cell;
        ReferenceGeometry m_reference;
    };
} // namespace torchfea
