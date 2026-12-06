#pragma once
#include "fea_inp.h"
#include "model/part.h"

namespace torchfea
{
    /// Converts labeled INP geometry, element sets and solid sections into a solver part.
    /// @param[in] p_input Source input deck.
    /// @return Owned part with zero-based indices.
    Part part_from_inp(const FeaInp &p_input);
    /// Imports part-local labels independently and shares material records across parts.
    ///
    /// @param[in] p_input Input.
    /// @return Part definitions in input-deck order.
    std::vector<Part> parts_from_inp(const FeaInp &p_input);
    /// Returns editable part fields using the same label, section and surface conversion as the solver.
    /// @param[in] p_input INP source document.
    /// @return JSON array of editable part definitions.
    std::string editable_inp_parts(const FeaInp &p_input);
} // namespace torchfea
