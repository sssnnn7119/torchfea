#include "assembly/boundarys/base.h"

namespace torchfea
{
    BoundaryRuntime::BoundaryRuntime(const torch::Device p_device)
    {
        this->m_device = p_device;
    }
}  // namespace torchfea
