#pragma once

#include "inp/records.h"

#include <string_view>

namespace torchfea::inp::text
{
    /// Parses a complete input deck and groups the records into blocks.
    ///
    /// @param[in] p_input Source bytes with their original line endings.
    /// @return Top-level records in input order.
    RecordList parse(std::string_view p_input);
}  // namespace torchfea::inp::text
