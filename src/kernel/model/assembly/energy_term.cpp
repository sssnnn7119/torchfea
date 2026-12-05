#include "model/assembly/energy_term.h"
#include "model/assembly.h"
#include "model/elements/factory.h"
#include "model/elements/dimension3/isoparametric.h"
#include "model/elements/reference_cell.h"
#include "model/loads/pressure_block.h"
#include "model/loads/body_force.h"
#include "model/loads/isoparametric_pressure.h"

namespace torchfea
{
    std::vector<EnergyTerm> energy_terms(const Assembly &p_assembly, const Tensor &p_reference)
    {
        std::vector<EnergyTerm> terms;
        const auto &part = *p_assembly.m_instance.m_part;
        for (const auto &block : part.m_element_blocks)
            if (p_assembly.block_enabled(block.m_type) && !p_assembly.m_material_overrides.contains(block.m_type))
                terms.push_back({make_element(block, p_reference), 1, {}});
        for (const auto &[type, regions] : p_assembly.m_material_overrides)
        {
            if (!p_assembly.block_enabled(type))
                continue;
            const auto &cells = part.m_cells.at(type);
            const auto width = reference_cell(part.block_type(type)).m_coefficients.size();
            for (const auto &region : regions)
            {
                ElementBlock block;
                block.m_type = part.block_type(type);
                if (region.m_whole_block)
                    block.m_indices = cells;
                else
                    for (int row : region.m_rows)
                    {
                        if (row < 0 || static_cast<size_t>(row) >= cells.size() / width)
                            throw std::invalid_argument("Material row out of range");
                        const auto first = cells.begin() + row * width;
                        block.m_indices.insert(block.m_indices.end(), first, first + width);
                    }
                if (!block.m_indices.empty())
                    terms.push_back(
                        {std::make_unique<IsoparametricSolid>(block, p_reference, region), 1, {}});
            }
        }
        int64_t load_index = 0;
        for (const auto &load : p_assembly.m_loads)
        {
            if (load.m_kind != LoadKind::pressure)
            {
                if (load.m_kind == LoadKind::body_force)
                {
                    const auto key = part.table_name(load.m_instance, load.m_set);
                    for (int axis = 0; axis < 3; ++axis)
                        terms.push_back({std::make_unique<BodyForceBlock>(
                                             part.block_type(key), part.m_cells.at(key), p_reference, axis),
                                         load.m_parameters[axis],
                                         {},
                                         load_index + axis});
                }
                load_index += load.m_parameters.size();
                continue;
            }
            const auto &faces = part.m_surface_cells.at(part.table_name(load.m_instance, load.m_set));
            for (const auto &[width, indices] : faces)
            {
                if (width == 3)
                    terms.push_back(
                        {std::make_unique<PressureBlock>(indices), load.m_parameters[0], {}, load_index});
                else
                    terms.push_back({std::make_unique<IsoparametricPressure>(width, indices, p_reference.device()),
                                     load.m_parameters[0],
                                     {},
                                     load_index});
            }
            ++load_index;
        }
        for (auto &term : terms)
            term.m_block->m_nodes = term.m_block->m_nodes.to(p_reference.device());
        return terms;
    }
} // namespace torchfea
