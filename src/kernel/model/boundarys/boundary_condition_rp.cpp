#include "model/boundarys/boundary_condition_rp.h"
#include <stdexcept>

namespace torchfea
{
    void BoundaryConditionRp::apply(const BoundaryDefinition &p_boundary, const Instance &,
                                    FixedComponents &p_fixed) const
    {
        p_fixed.m_reference_points.at(p_boundary.m_reference) |= p_boundary.m_axes;
    }

    void BoundaryConditionRp::validate_target(const BoundaryDefinition &p_boundary, const Instance &,
                                              size_t p_reference_count) const
    {
        if (static_cast<size_t>(p_boundary.m_reference) >= p_reference_count)
            throw std::invalid_argument("Unknown boundary reference point");
    }

    int BoundaryConditionRp::component_mask() const
    {
        return 63;
    }
} // namespace torchfea
