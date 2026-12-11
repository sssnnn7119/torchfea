#include "model/part.h"

namespace torchfea
{
    torch::Tensor Part::get_nodes() const
    {
        const auto &nodes = this->_get_parameters().m_nodes;
        TORCH_CHECK(nodes.defined() && nodes.is_floating_point() && nodes.dim() == 2 && nodes.size(1) == 3,
                    "PartParameters requires floating reference coordinates [node,3].");
        return this->get_parameters().m_nodes;
    }
}  // namespace torchfea
