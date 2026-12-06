#include "model/instance.h"

namespace torchfea
{
    Instance::Instance(std::string p_name, std::shared_ptr<const Part> p_part)
        : m_name(std::move(p_name)), m_part(std::move(p_part)) {}

    size_t Instance::redundant_dof_count() const
    {
        return m_part ? 3 * m_part->m_nodes.size() : 0;
    }
} // namespace torchfea
