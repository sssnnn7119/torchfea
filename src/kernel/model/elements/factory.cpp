#include "model/elements/factory.h"

#include "model/elements/dimension3/tetrahedral.h"

namespace torchfea
{
    std::unique_ptr<EnergyBlock> make_element(const ElementBlock &p_block, const Tensor &p_reference)
    {
        if (p_block.m_type == "C3D4")
        {
            return std::make_unique<C3D4>(p_block, p_reference);
        }
        throw std::invalid_argument("Unsupported element type: " + p_block.m_type);
    }

} // namespace torchfea
