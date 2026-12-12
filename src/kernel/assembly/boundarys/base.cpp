#include "assembly/boundarys/base.h"

namespace torchfea
{
    BoundaryRuntime::BoundaryRuntime(const torch::Device p_device)
    {
        this->m_device = resolve_device(p_device);
    }
}  // namespace torchfea
