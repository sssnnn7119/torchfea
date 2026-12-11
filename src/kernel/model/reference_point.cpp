#include "model/reference_point.h"

namespace torchfea
{
    void ReferencePoint::update(const Assembler &)
    {
        const auto &node = this->_get_parameters().m_node;
        TORCH_CHECK(node.defined() && node.is_floating_point() && node.sizes() == at::IntArrayRef{3},
                    "Reference point requires a floating position [3].");
    }
}  // namespace torchfea
