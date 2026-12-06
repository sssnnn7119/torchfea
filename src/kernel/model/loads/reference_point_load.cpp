#include "model/loads/reference_point_load.h"

namespace torchfea
{
    ReferencePointLoad::ReferencePointLoad(int p_component) : m_component(p_component) {}

    size_t ReferencePointLoad::parameter_count() const
    {
        return 3;
    }

    void ReferencePointLoad::validate_target(const Load &p_load, const Part &, size_t p_reference_count) const
    {
        if (p_load.m_reference < 0 || static_cast<size_t>(p_load.m_reference) >= p_reference_count)
            throw std::invalid_argument("Unknown load reference point");
    }

    std::optional<int> ReferencePointLoad::reference_component() const
    {
        return m_component;
    }
} // namespace torchfea
