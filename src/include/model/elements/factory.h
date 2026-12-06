#pragma once
#include "model/elements/base.h"

namespace torchfea
{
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
