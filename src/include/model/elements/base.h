#pragma once
#include "model/elements/element_block.h"
#include "model/elements/material_region.h"
#include "model/elements/materials/base.h"
#include "model/elements/reference_cell.h"
#include "model/energy_evaluation.h"

namespace torchfea
{
    /// Owns the connectivity and constitutive model of a solid element block.
    class BaseElement
    {
      public:
        /// Returns the initialized connectivity in assembly node order.
        /// @return Borrowed tensor with one row of node indices per cell.
        const Tensor &cells() const { return m_cells; }

        /// Initializes the element on its undeformed mesh with the selected material.
        /// @param[in] p_block Connectivity and imported material parameters.
        /// @param[in] p_nodes Undeformed coordinates in mesh order.
        /// @param[in] p_region Optional material assignment for this block.
        virtual void initialize(const ElementBlock &p_block, const Tensor &p_nodes,
                                const std::optional<MaterialRegion> &p_region = {}) = 0;

        /// Evaluates a batch of elements in the current configuration.
        /// @param[in] p_positions Cartesian positions of shape [cell, node, axis].
        /// @param[in] p_first_cell First cell in the batch within the initialized element.
        /// @param[in] p_derivatives Requests the nodal residual.
        /// @param[in] p_tangent Requests the consistent tangent with the residual.
        /// @return Per-cell energy and requested derivatives in node-major order.
        virtual EnergyEvaluation evaluate(const Tensor &p_positions, int64_t p_first_cell,
                                          bool p_derivatives, bool p_tangent = true) const = 0;

        /// Releases the connectivity, material and integration data owned by the element.
        virtual ~BaseElement() = default;

      protected:
        /// Binds the initialized connectivity and constitutive model.
        /// @param[in] p_block Connectivity and imported material parameters.
        /// @param[in] p_nodes Undeformed coordinates in mesh order.
        /// @param[in] p_cells Connectivity on the reference coordinates' device.
        /// @param[in] p_region Optional material assignment for this block.
        void initialize_block(const ElementBlock &p_block, const Tensor &p_nodes, Tensor p_cells,
                              const std::optional<MaterialRegion> &p_region);
        std::unique_ptr<BaseMaterial> m_material;

      private:
        Tensor m_cells;
    };

    /// Constructs the concrete solid element registered for a block.
    /// @param[in] p_block Connectivity and material properties in element order.
    /// @param[in] p_reference Undeformed nodal coordinates in mesh order.
    /// @param[in] p_region Optional material assignment for these cells.
    /// @return Owned solid element.
    std::unique_ptr<BaseElement> make_element(const ElementBlock &p_block, const Tensor &p_reference,
                                              const std::optional<MaterialRegion> &p_region = {});
    /// Returns the static reference rule of a registered solid element.
    /// @param[in] p_name Name of the solid element type.
    /// @return Interpolation, quadrature and face numbering of the element type.
    const ReferenceCell &solid_reference_cell(const std::string &p_name);
} // namespace torchfea
