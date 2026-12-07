#pragma once
#include "model/elements/element_block.h"
#include "model/elements/material_region.h"
#include "model/elements/materials/base.h"
#include "model/elements/reference_cell.h"
#include "utils/tensor.h"

namespace torchfea
{
    /// Owns the connectivity and constitutive model of a solid element block.
    class BaseElement
    {
      protected:
        /// Stores the local quadrature results of a batch of solid cells.
        struct CellEvaluation
        {
            Tensor m_energy;   ///< Strain energy per cell.
            Tensor m_residual; ///< Local residual in [cell, row] order.
            Tensor m_tangent;  ///< Local tangent in [cell, row, column] order.
        };

      public:
        /// Returns the initialized connectivity in the node order supplied at initialization.
        /// @return Borrowed tensor with one row of node indices per cell.
        const Tensor &cells() const { return _elems; }

        /// Initializes the element on its undeformed mesh with the selected material.
        /// @param[in] p_block Connectivity and imported material parameters.
        /// @param[in] p_nodes Undeformed coordinates in mesh order.
        /// @param[in] p_region Optional material assignment for this block.
        /// @param[in] p_with_tangent Whether to prepare the sparse second-derivative indices.
        virtual void initialize(const ElementBlock &p_block, const Tensor &p_nodes,
                                const std::optional<MaterialRegion> &p_region = {}, bool p_with_tangent = true) = 0;

        /// Integrates the stored cells at the supplied redundant coordinates.
        /// @param[in] RGC Nodal displacements in the part's node order.
        /// @param[in] rotation_matrix Optional rotation from element axes to the displacement frame.
        /// @return Scalar strain energy.
        Tensor potential_Energy(const Tensor &RGC, const std::optional<Tensor> &rotation_matrix = {}) const;

        /// Integrates internal force and the optional sparse tangent for this element block.
        /// @param[in] RGC Nodal displacements in the part's node order.
        /// @param[in] rotation_matrix Optional rotation from element axes to the displacement frame.
        /// @param[in] if_onlyforce Whether to omit the tangent.
        /// @return Force indices and values, followed by the optional COO tangent.
        std::vector<Tensor> structural_Force(const Tensor &RGC, const std::optional<Tensor> &rotation_matrix = {},
                                             bool if_onlyforce = false) const;

        /// Releases the connectivity, material and integration data owned by the element.
        virtual ~BaseElement() = default;

        /// Evaluates a batch of elements in the current configuration.
        /// @param[in] p_positions Cartesian positions of shape [cell, node, axis].
        /// @param[in] p_first_cell First cell in the batch within the initialized element.
        /// @param[in] p_derivatives Requests the nodal residual.
        /// @param[in] p_tangent Requests the consistent tangent with the residual.
        /// @return Per-cell energy and requested derivatives in node-major order.
        virtual CellEvaluation evaluate(const Tensor &p_positions, int64_t p_first_cell,
                                          bool p_derivatives, bool p_tangent = true) const = 0;

      protected:
        /// Binds the initialized connectivity and constitutive model.
        /// @param[in] p_block Connectivity and imported material parameters.
        /// @param[in] p_nodes Undeformed coordinates in mesh order.
        /// @param[in] p_cells Connectivity on the reference coordinates' device.
        /// @param[in] p_region Optional material assignment for this block.
        /// @param[in] p_with_tangent Whether to prepare the tangent indices.
        void initialize_block(const ElementBlock &p_block, const Tensor &p_nodes, Tensor p_cells,
                              const std::optional<MaterialRegion> &p_region, bool p_with_tangent);
        std::unique_ptr<Materials_Base> m_material;

      private:
        /// Prepares the local COO indices and maps each cell Hessian to them.
        void prepare_stiffness();

        /// Accumulates batched cell Hessians into the CPU tangent storage.
        /// @param[in] p_offsets Starting slot of each connected node pair.
        /// @param[in] p_tangent Batched Hessians in cell, row, column order.
        /// @param[in,out] p_values Packed COO tangent values.
        void add_cell_tangent(const Tensor &p_offsets, const Tensor &p_tangent, Tensor &p_values) const;

        static constexpr int64_t m_integration_batch_size = 4096; ///< Maximum cells integrated in one batch.
        Tensor nodes; ///< Reference coordinates in part node order.
        Tensor _elems; ///< Zero-based connectivity in the block's cell order.
        Tensor _indices_force; ///< Local force indices in cell and component order.
        Tensor _indices_matrix; ///< Unique local COO tangent indices.
        Tensor _index_matrix_coalesce; ///< First tangent slot for each node pair of each cell.
    };

    /// Constructs the concrete solid element registered for a block.
    /// @param[in] p_block Connectivity and material properties in element order.
    /// @param[in] p_reference Undeformed nodal coordinates in mesh order.
    /// @param[in] p_region Optional material assignment for these cells.
    /// @param[in] p_with_tangent Whether to prepare the tangent indices.
    /// @return Owned solid element.
    std::unique_ptr<BaseElement> make_element(const ElementBlock &p_block, const Tensor &p_reference,
                                              const std::optional<MaterialRegion> &p_region = {},
                                              bool p_with_tangent = true);
    /// Returns the static reference rule of a registered solid element.
    /// @param[in] p_name Name of the solid element type.
    /// @return Interpolation, quadrature and face numbering of the element type.
    const ReferenceCell &solid_reference_cell(const std::string &p_name);
} // namespace torchfea
