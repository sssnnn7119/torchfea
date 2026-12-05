#include "model/assembly/energy_term.h"
#include "model/assembly.h"
#include "model/elements/factory.h"
#include "model/loads/pressure_block.h"

namespace torchfea
{
    std::vector<EnergyTerm> energy_terms(const Assembly &p_assembly, const Tensor &p_reference)
    {
        std::vector<EnergyTerm> terms;
        const auto &part = *p_assembly.m_instance.m_part;
        terms.push_back({make_element(part.m_elements, p_reference), 1, {}});
        for (const auto &pressure : p_assembly.m_loads)
        {
            if (pressure.m_instance != p_assembly.m_instance.m_name || !std::isfinite(pressure.m_value))
            {
                throw std::invalid_argument("Invalid pressure on " + pressure.m_instance);
            }
            terms.push_back({std::make_unique<PressureBlock>(part.m_surfaces.at(pressure.m_surface)),
                               pressure.m_value, {}});
        }
        return terms;
    }
} // namespace torchfea
