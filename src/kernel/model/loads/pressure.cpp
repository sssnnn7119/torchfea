#include "model/loads/pressure.h"
#include "model/loads/isoparametric_pressure.h"
#include "model/loads/pressure_block.h"
#include "model/part.h"

namespace torchfea
{
    size_t Pressure::parameter_count() const
    {
        return 1;
    }

    void Pressure::validate_target(const Load &p_load, const Part &p_part, size_t) const
    {
        if (!p_part.m_surfaces.contains(p_part.table_name(p_load.m_instance, p_load.m_set)))
            throw std::invalid_argument("Unknown load target " + p_load.m_set);
    }

    void Pressure::mark_nodes(const Load &p_load, const Part &p_part, std::vector<bool> &p_active) const
    {
        const auto &faces = p_part.m_surface_cells.at(p_part.table_name(p_load.m_instance, p_load.m_set));
        for (const auto &[width, indices] : faces)
            for (const int node : indices)
                p_active[node] = true;
    }

    std::vector<ContinuousLoad::Component>
    Pressure::integration_blocks(const Load &p_load, const Part &p_part, const Tensor &p_reference) const
    {
        const auto &faces = p_part.m_surface_cells.at(p_part.table_name(p_load.m_instance, p_load.m_set));
        std::vector<Component> blocks;
        for (const auto &[width, indices] : faces)
        {
            if (width == 3)
                blocks.push_back({std::make_unique<PressureBlock>(indices), 0});
            else
                blocks.push_back(
                    {std::make_unique<IsoparametricPressure>(width, indices, p_reference.device()), 0});
        }
        return blocks;
    }
} // namespace torchfea
