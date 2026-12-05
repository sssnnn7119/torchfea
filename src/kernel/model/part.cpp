#include "model/part.h"

namespace torchfea
{
    std::string Part::table_name(const std::string &p_instance, const std::string &p_name) const
    {
        if (m_instance_sizes.empty() && p_instance == m_name)
            return p_name;
        if (!m_instance_sizes.contains(p_instance))
            throw std::invalid_argument("Unknown instance " + p_instance);
        return std::to_string(p_instance.size()) + ":" + p_instance + p_name;
    }

    const std::string &Part::block_type(const std::string &p_name) const
    {
        if (m_block_types.empty())
            return p_name;
        return m_block_types.at(p_name);
    }
} // namespace torchfea
