#pragma once
#include "model/elements/element_block.h"
#include "model/elements/material_region.h"
#include "model/elements/materials/base.h"
#include "model/elements/reference_cell.h"
#include "model/energy_block.h"

namespace torchfea
{
    /// Owns the connectivity and constitutive model of a solid element block.
    class BaseElement : public EnergyBlock
    {
      public:
        /// Initializes the element on its undeformed mesh with the selected material.
        /// @param[in] p_block Connectivity and imported material parameters.
        /// @param[in] p_nodes Undeformed coordinates in mesh order.
        /// @param[in] p_region Optional material assignment for this block.
        virtual void initialize(const ElementBlock &p_block, const Tensor &p_nodes,
                                const std::optional<MaterialRegion> &p_region = {}) = 0;

      protected:
        /// Binds the initialized connectivity and constitutive model.
        /// @param[in] p_block Connectivity and imported material parameters.
        /// @param[in] p_nodes Undeformed coordinates in mesh order.
        /// @param[in] p_cells Connectivity on the reference coordinates' device.
        /// @param[in] p_region Optional material assignment for this block.
        void initialize_block(const ElementBlock &p_block, const Tensor &p_nodes, Tensor p_cells,
                              const std::optional<MaterialRegion> &p_region);
        std::unique_ptr<BaseMaterial> m_material;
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
