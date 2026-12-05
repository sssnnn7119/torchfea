#pragma once
#include "fea_inp.h"
#include "model/part.h"

namespace torchfea
{
    /// Converts labeled INP geometry, element sets and solid sections into a solver part.
    /// @param[in] p_input Source input deck.
    /// @return Owned part with zero-based indices.
    Part part_from_inp(const FeaInp &p_input);
} // namespace torchfea
