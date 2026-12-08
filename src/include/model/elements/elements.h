#pragma once

#include "model/elements/dimension3/element_3d.h"

namespace torchfea
{
    /// Constructs a block from its Python element class name, element tags and connectivity.
    ///
    /// @param[in] p_element_type Original Python solid element class name.
    /// @param[in] p_elems_index Element tags in connectivity row order.
    /// @param[in] p_elems Zero-based node indices [element, local node].
    /// @return Newly constructed solid element block.
    std::shared_ptr<BaseElement> initialize_element(const std::string &p_element_type,
                                                    const torch::Tensor &p_elems_index,
                                                    const torch::Tensor &p_elems);
} // namespace torchfea
