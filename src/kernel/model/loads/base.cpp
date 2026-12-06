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

    void BaseLoad::initialize(const Load &, const Part &, const Tensor &) {}

    EnergyEvaluation BaseLoad::evaluate(const Tensor &, size_t, int64_t, const Tensor &, bool, bool) const
    {
        throw std::logic_error("This load has no nodal potential");
    }

    std::unique_ptr<BaseLoad> make_load(LoadKind p_kind)
    {
        switch (p_kind)
        {
        case LoadKind::pressure:
            return std::make_unique<Pressure>();
        case LoadKind::body_force:
            return std::make_unique<BodyForce>();
        case LoadKind::concentrated_force:
            return std::make_unique<ConcentrateForce>();
        case LoadKind::moment:
            return std::make_unique<Moment>();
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
