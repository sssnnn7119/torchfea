#include "model/assembly/snapshot.h"
#include "model/assembly/reduced_coordinates.h"
#include "model/assembly/analysis.h"
#include "model/elements/base.h"
#include "model/elements/reference_cell.h"
#include "model/loads/base.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace torchfea
{
    AssemblyAnalysis AssemblySnapshot::initialize() const
    {
        return AssemblyAnalysis(*this, {}, {}, true);
    }

    AssemblyAnalysis AssemblySnapshot::initialize_force() const
    {
        return AssemblyAnalysis(*this, {}, {}, false);
    }

    std::vector<std::unique_ptr<BaseElement>> AssemblySnapshot::initialize_elements(const Tensor &p_reference) const
    {
        std::vector<std::unique_ptr<BaseElement>> elements;
        const auto &part = *m_instance.m_part;
        for (const auto &block : part.m_element_blocks)
            if (block_enabled(block.m_type) && !m_material_overrides.contains(block.m_type))
                elements.push_back(make_element(block, p_reference));
        for (const auto &[block_name, regions] : m_material_overrides)
        {
            if (!block_enabled(block_name))
                continue;
            const auto &cells = part.m_cells.at(block_name);
            const auto width = reference_cell(part.block_type(block_name)).m_coefficients.size();
            for (const auto &region : regions)
            {
                ElementBlock block;
                block.m_type = part.block_type(block_name);
                if (region.m_whole_block)
                    block.m_indices = cells;
                else
                    for (const int element_row : region.m_rows)
                    {
                        if (element_row < 0 || static_cast<size_t>(element_row) >= cells.size() / width)
                            throw std::invalid_argument("Material row out of range");
                        const auto first = cells.begin() + element_row * width;
                        block.m_indices.insert(block.m_indices.end(), first, first + width);
                    }
                if (!block.m_indices.empty())
                    elements.push_back(make_element(block, p_reference, region));
            }
        }
        return elements;
    }

    bool AssemblySnapshot::block_enabled(const std::string &p_block) const
    {
        const auto &owners = m_instance.m_part->m_block_instances;
        return m_disabled_instances.empty() ||
               !m_disabled_instances.contains(owners.empty() ? m_instance.m_name : owners.at(p_block));
    }

    Tensor AssemblySnapshot::assemble_force(const Tensor &p_gc, const Tensor &p_reference,
                                    const Tensor &p_loads) const
    {
        return AssemblyAnalysis(*this, p_reference, p_loads, false).assemble_force(p_gc);
    }

    Tensor AssemblySnapshot::potential_energy(const Tensor &p_gc, const Tensor &p_reference,
                                              const Tensor &p_loads) const
    {
        return AssemblyAnalysis(*this, p_reference, p_loads, false).potential_energy(p_gc);
    }

    void AssemblySnapshot::require_node_set(const std::string &p_instance, const std::string &p_node_set) const
    {
        if (!m_instance.m_part || !m_instance.node_set(m_instance.m_part->table_name(p_instance, p_node_set)))
        {
            throw std::invalid_argument("Unknown instance or node set: " + p_instance + "/" + p_node_set);
        }
    }
    void AssemblySnapshot::freeze_load_parameters()
    {
        for (auto &entry : m_loads)
        {
            auto &load = entry.object();
            load.set_parameters(load.parameters().clone());
        }
    }
    size_t AssemblySnapshot::load_parameter_count() const
    {
        size_t count = 0;
        for (const auto &load : m_loads)
            count += load.object().values().size();
        return count;
    }
    std::vector<double> AssemblySnapshot::load_parameters() const
    {
        std::vector<double> values;
        for (const auto &load : m_loads)
        {
            const auto prescribed = load.object().values();
            values.insert(values.end(), prescribed.begin(), prescribed.end());
        }
        return values;
    }
    void AssemblySnapshot::add_load(std::string p_name, RegisteredLoad::Model p_load)
    {
        RegisteredLoad entry{std::move(p_name), std::move(p_load)};
        const auto &load = entry.object();
        const auto values = load.values();
        if (!m_instance.m_part || values.size() != Load{.m_kind = load.kind()}.parameter_count() ||
            !std::all_of(values.begin(), values.end(),
                         [](double p_value) { return std::isfinite(p_value); }))
            throw std::invalid_argument("Invalid load parameters");
        load.validate_target(*m_instance.m_part, m_reference_points.size());
        if (entry.m_name.empty() || std::any_of(m_loads.begin(), m_loads.end(), [&](const RegisteredLoad &p_other) {
                return p_other.m_name == entry.m_name;
            }))
            throw std::invalid_argument("Empty or duplicate load name");
        m_loads.push_back(std::move(entry));
    }
    void AssemblySnapshot::add_boundary(BoundaryDefinition p_boundary)
    {
        boundary_model(p_boundary).validate(p_boundary, m_instance, m_reference_points.size());
        m_boundaries.push_back(std::move(p_boundary));
    }
    int AssemblySnapshot::add_reference_point(ReferencePoint p_reference)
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
    void AssemblySnapshot::add_constraint(Couple p_constraint)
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
