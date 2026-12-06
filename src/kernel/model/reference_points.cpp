#include "model/reference_points.h"

namespace torchfea
{
    ReferencePoint::ReferencePoint(Point p_location, std::string p_name)
        : m_location(p_location), m_name(std::move(p_name)) {}

    size_t ReferencePoint::redundant_dof_count() const
    {
        return 6;
    }
} // namespace torchfea
