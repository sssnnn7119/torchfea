#include "model/loads/base.h"
#include "model/loads/body_force.h"
#include "model/loads/reference_point_load.h"
#include "model/loads/pressure.h"
#include <stdexcept>

namespace torchfea
{
    void BaseLoad::mark_nodes(const Load &, const Part &, std::vector<bool> &) const {}

    std::optional<int> BaseLoad::reference_component() const
    {
        return std::nullopt;
    }

    std::vector<ContinuousLoad::Component> ContinuousLoad::integration_blocks(const Load &, const Part &,
                                                                              const Tensor &) const
    {
        return {};
    }

    void ContinuousLoad::append_energy_terms(const Load &p_load, const Part &p_part,
                                             const Tensor &p_reference, int64_t p_parameter_offset,
                                             std::vector<EnergyTerm> &p_terms) const
    {
        for (auto &component : integration_blocks(p_load, p_part, p_reference))
        {
            const auto parameter = component.m_parameter;
            p_terms.push_back({std::move(component.m_block),
                               p_load.values()[parameter],
                               {},
                               p_parameter_offset + parameter});
        }
    }

    const BaseLoad &load_model(LoadKind p_kind)
    {
        static const Pressure pressure;
        static const BodyForce body_force;
        static const ConcentrateForce force;
        static const Moment moment;
        switch (p_kind)
        {
        case LoadKind::pressure:
            return pressure;
        case LoadKind::body_force:
            return body_force;
        case LoadKind::concentrated_force:
            return force;
        case LoadKind::moment:
            return moment;
        }
        throw std::invalid_argument("Unknown load kind");
    }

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

    ConcentrateForce::ConcentrateForce() : ReferencePointLoad(0) {}

    Moment::Moment() : ReferencePointLoad(3) {}
} // namespace torchfea
