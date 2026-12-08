#include "model/reference_point.h"

#include "detail/tensor_graph.h"

namespace torchfea
{
    ReferencePoint::ReferencePoint(torch::Tensor p_node)
    {
        this->m_node = std::move(p_node);
        this->m_RGC_requirements = {6};
    }
    void ReferencePoint::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->BaseObj::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_node);
    }
} // namespace torchfea
