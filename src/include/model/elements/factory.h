#pragma once
#include "model/energy_block.h"
#include "model/elements/element_block.h"
#include <memory>

namespace torchfea
{
    /// Constructs the kernel registered for an element block.
    /// @param[in] p_block Connectivity and material properties in element order.
    /// @param[in] p_reference Undeformed nodal coordinates in mesh order.
    /// @return Owned element kernel.
    std::unique_ptr<EnergyBlock> make_element(const ElementBlock &p_block, const Tensor &p_reference);
} // namespace torchfea
