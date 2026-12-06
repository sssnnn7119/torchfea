#include "model/assembly.h"
#include "model/assembly/reduced_coordinates.h"
#include "model/assembly/energy_term.h"
#include "model/assembly/potential.h"
#include "model/loads/base.h"
#include <torch/csrc/autograd/autograd.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace torchfea
{
    Potential Assembly::prepare_potential() const &
    {
        return Potential(*this);
    }

    bool Assembly::block_enabled(const std::string &p_block) const
    {
        const auto &owners = m_instance.m_part->m_block_instances;
        return m_disabled_instances.empty() ||
               !m_disabled_instances.contains(owners.empty() ? m_instance.m_name : owners.at(p_block));
    }

    Tensor Assembly::assemble_force(const Tensor &p_gc, const Tensor &p_reference,
                                    const Tensor &p_loads) const
    {
        const ReducedCoordinates coordinates(*this);
        const auto displacement = coordinates.displacement(p_gc, p_reference);
        const auto reference = p_reference.to(m_device);
        const auto positions = reference + displacement.to(m_device);
        const auto loads = p_loads.to(m_device);
        auto force = at::zeros_like(positions);
        const auto terms = energy_terms(*this, reference);
        for (const auto &term : terms)
        {
            const auto &block = *term.m_block;
            const auto local = positions.index({block.m_nodes});
            auto residual = block.evaluate(local, 0, true, false).m_residual.reshape({-1, 3});
            if (term.m_load_index >= 0)
                residual = loads[term.m_load_index] * residual;
            force = force.index_add(0, block.m_nodes.flatten(), residual);
        }
        // Apply the transpose of the kinematic map, retaining its dependence on the reference geometry.
        return torch::autograd::grad({displacement}, {p_gc}, {force.to(p_gc.device())}, true, true).front() +
               coordinates.reference_load_residual(p_loads);
    }

    void Assembly::require_node_set(const std::string &p_instance, const std::string &p_node_set) const
    {
        if (!m_instance.m_part || !m_instance.node_set(m_instance.m_part->table_name(p_instance, p_node_set)))
        {
            throw std::invalid_argument("Unknown instance or node set: " + p_instance + "/" + p_node_set);
        }
    }
    void Assembly::freeze_load_parameters()
    {
        for (auto &load : m_loads)
            load.m_parameters = load.m_parameters.clone();
    }
    size_t Assembly::load_parameter_count() const
    {
        size_t count = 0;
        for (const auto &load : m_loads)
            count += load.values().size();
        return count;
    }
    std::vector<double> Assembly::load_parameters() const
    {
        std::vector<double> values;
        for (const auto &load : m_loads)
            values.insert(values.end(), load.values().begin(), load.values().end());
        return values;
    }
    void Assembly::add_load(Load p_load)
    {
        const auto &model = load_model(p_load.m_kind);
        if (!m_instance.m_part || p_load.values().size() != model.parameter_count() ||
            !std::all_of(p_load.values().begin(), p_load.values().end(),
                         [](double p_value) { return std::isfinite(p_value); }))
            throw std::invalid_argument("Invalid load parameters");
        model.validate_target(p_load, *m_instance.m_part, m_reference_points.size());
        if (p_load.m_name.empty() || std::any_of(m_loads.begin(), m_loads.end(), [&](const Load &other) {
                return other.m_name == p_load.m_name;
            }))
            throw std::invalid_argument("Empty or duplicate load name");
        m_loads.push_back(std::move(p_load));
    }
    void Assembly::add_boundary(BoundaryDefinition p_boundary)
    {
        boundary_model(p_boundary).validate(p_boundary, m_instance, m_reference_points.size());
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
