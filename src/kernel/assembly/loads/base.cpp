#include "assembly/loads/base.h"

namespace torchfea
{
    torch::Tensor BaseLoadRuntime::_field(const torch::Tensor &p_value, const int64_t p_size) const
    {
        TORCH_CHECK(p_value.defined() && p_value.is_floating_point() && p_value.numel() == p_size,
                    "Expected a floating load field with ", p_size, " entries.");
        return p_value.to(this->m_device, torch::kDouble).reshape({p_size});
    }
} // namespace torchfea
