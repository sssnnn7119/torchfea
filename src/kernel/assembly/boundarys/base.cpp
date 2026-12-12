#include "assembly/boundarys/base.h"

namespace torchfea
{
    torch::Tensor BoundaryRuntime::get_output_dofs() const
    {
        return this->m_indices.clone();
    }

    void BoundaryRuntime::set_required_DoFs(torch::Tensor &p_mask) const
    {
        p_mask.index_fill_(0, this->get_output_dofs(), false);
    }
}  // namespace torchfea
