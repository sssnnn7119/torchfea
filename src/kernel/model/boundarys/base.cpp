#include "model/boundarys/base.h"
#include "model/boundarys/boundary_condition.h"
#include "model/boundarys/boundary_condition_rp.h"
#include "model/instance.h"

namespace torchfea
{
    void BaseBoundary::validate(const BoundaryDefinition &p_boundary, const Instance &p_instance,
                                size_t p_reference_count) const
    {
        validate_target(p_boundary, p_instance, p_reference_count);
        if (p_boundary.m_axes < 0 || p_boundary.m_axes > component_mask())
            throw std::invalid_argument("Invalid constrained components");
    }

    const BaseBoundary &boundary_model(const BoundaryDefinition &p_boundary)
    {
        static const BoundaryCondition nodal;
        static const BoundaryConditionRp reference_point;
        if (p_boundary.m_reference < 0)
            return nodal;
        return reference_point;
    }

    FixedComponents fixed_components(const Instance &p_instance,
                                     const std::vector<BoundaryDefinition> &p_boundaries,
                                     size_t p_reference_count)
    {
        FixedComponents masks{std::vector<int>(p_instance.m_part->m_nodes.size()),
                              std::vector<int>(p_reference_count)};
        for (const auto &boundary : p_boundaries)
            boundary_model(boundary).apply(boundary, p_instance, masks);
        return masks;
    }
} // namespace torchfea
