#pragma once
#include "model/energy_block.h"
#include <memory>
namespace torchfea
{
    struct EnergyTerm
    {
        std::unique_ptr<EnergyBlock> m_block;
        double m_scale;
        // Scalar row offsets within a tangent column, indexed by local column node, cell, row node.
        Tensor m_row_offsets;
    };
} // namespace torchfea
