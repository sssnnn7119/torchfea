#pragma once
#include "model/energy_block.h"
#include <memory>
namespace torchfea
{
    class Assembly;
    struct EnergyTerm
    {
        std::unique_ptr<EnergyBlock> m_block;
        double m_scale;
        // Scalar row offsets within a tangent column, indexed by local column node, cell, row node.
        Tensor m_row_offsets;
        int64_t m_load_index = -1;
    };
    /// Builds the element and load blocks at the supplied reference coordinates.
    ///
    /// @param[in] p_assembly Geometry, constraints and loads of the analysis.
    /// @param[in] p_reference Index of the reference point in assembly order.
    /// @return Element and load blocks at the supplied reference coordinates.
    std::vector<EnergyTerm> energy_terms(const Assembly &p_assembly, const Tensor &p_reference);
} // namespace torchfea
