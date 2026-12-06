#include "model/obj_base.h"

namespace torchfea
{
    std::size_t BaseObject::redundant_dof_count() const
    {
        return 0;
    }
} // namespace torchfea
