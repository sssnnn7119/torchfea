#pragma once

#include "arguments.h"

namespace torchfea::cli
{
    /// Runs one conversion, inspection, validation or solve and writes the requested outputs.
    ///
    /// @param[in] p_args Parsed command-line options.
    /// @return Zero for success, three for incomplete equilibrium, four for output errors.
    int run(const Arguments &p_args);
} // namespace torchfea::cli
