#include "model/assembly.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace torchfea
{
    void Assembly::require_node_set(const std::string &p_instance, const std::string &p_node_set) const
    {
        if (!m_instance.m_part || m_instance.m_name != p_instance ||
            !m_instance.m_part->m_node_sets.contains(p_node_set))
        {
            throw std::invalid_argument("Unknown instance or node set: " + p_instance + "/" + p_node_set);
        }
    }
    void Assembly::add_load(Pressure p_load)
    {
        if (!m_instance.m_part || m_instance.m_name != p_load.m_instance ||
            !m_instance.m_part->m_surfaces.contains(p_load.m_surface) || !std::isfinite(p_load.m_value))
        {
            throw std::invalid_argument("Invalid pressure on " + p_load.m_instance + "/" + p_load.m_surface);
        }
        if (p_load.m_name.empty() || std::any_of(m_loads.begin(), m_loads.end(), [&](const Pressure &p_existing)
                                                 { return p_existing.m_name == p_load.m_name; }))
        {
            throw std::invalid_argument("Empty or duplicate pressure name: " + p_load.m_name);
        }
        m_loads.push_back(std::move(p_load));
    }
    void Assembly::add_boundary(BoundaryCondition p_boundary)
    {
        require_node_set(p_boundary.m_instance, p_boundary.m_node_set);
        m_boundaries.push_back(std::move(p_boundary));
    }
    int Assembly::add_reference_point(ReferencePoint p_reference)
    {
        if (m_reference_points.size() >= INT32_MAX ||
            !std::all_of(p_reference.m_location.begin(), p_reference.m_location.end(),
                         [](double p_coordinate) { return std::isfinite(p_coordinate); }))
        {
            throw std::invalid_argument("Invalid reference point");
        }
        m_reference_points.push_back(p_reference);
        return static_cast<int>(m_reference_points.size() - 1);
    }
    void Assembly::add_constraint(Couple p_constraint)
    {
        require_node_set(p_constraint.m_instance, p_constraint.m_node_set);
        if (p_constraint.m_reference_point < 0 ||
            static_cast<size_t>(p_constraint.m_reference_point) >= m_reference_points.size())
        {
            throw std::invalid_argument("Unknown reference point for coupling");
        }
        m_constraints.push_back(std::move(p_constraint));
    }
} // namespace torchfea
