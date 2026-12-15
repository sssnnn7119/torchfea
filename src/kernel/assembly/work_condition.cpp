#include "assembly/work_condition.h"

#include "serialization/archive.h"

namespace torchfea
{
    WorkCondition WorkCondition::detached_copy() const
    {
        WorkCondition copy{this->m_name, {}};
        for (const auto &[name, parameters] : this->m_load_parameters)
        {
            TORCH_CHECK(parameters, "Missing load parameters for ", name);
            copy.m_load_parameters.emplace(name, parameters->detached_copy());
        }
        return copy;
    }

    void WorkCondition::serialize(archive::Writer &p_out) const
    {
        p_out.text(this->m_name);
        p_out.named(this->m_load_parameters);
    }

    WorkCondition WorkCondition::deserialize(archive::Reader &p_in)
    {
        WorkCondition step{p_in.text(), {}};
        if (!p_in.named(step.m_load_parameters))
        {
            return {};
        }
        return step;
    }
} // namespace torchfea
