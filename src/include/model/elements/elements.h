#pragma once

#include "model/elements/dimension3/element_3d.h"

namespace torchfea
{
    /// Returns the registered Python class name of a concrete solid block.
    ///
    /// @param[in] p_element Solid block whose runtime type is requested.
    /// @return Original element class name.
    std::string element_class_name(const BaseElement &p_element);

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
