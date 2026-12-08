#include "model/work_condition.h"

#include "detail/tensor_graph.h"

namespace torchfea
{
    void WorkCondition::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->Serializable::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_load_info);
    }
} // namespace torchfea
