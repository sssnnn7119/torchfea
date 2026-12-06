#include "model/assembly/energy_term.h"
#include "model/assembly.h"
#include "model/elements/factory.h"
#include "model/elements/reference_cell.h"
#include "model/loads/base.h"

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
                    terms.push_back({make_element(block, p_reference, region), 1, {}});
            }
        }
        int64_t parameter_offset = 0;
        for (const auto &load : p_assembly.m_loads)
        {
            load_model(load.m_kind).append_energy_terms(load, part, p_reference, parameter_offset, terms);
            parameter_offset += load.values().size();
        }
        for (auto &term : terms)
            term.m_block->m_nodes = term.m_block->m_nodes.to(p_reference.device());
        return terms;
    }
} // namespace torchfea
