#pragma once

#include "arguments.h"

namespace torchfea::cli
{
    /// Runs one conversion, inspection, validation or solve and writes the requested outputs.
    ///
    /// @param[in] p_args Parsed command-line options.
    /// @return Zero for success, one for solver errors, two for unknown input types,
    /// three for incomplete equilibrium and four for output errors.
    int run(const Arguments &p_args);
} // namespace torchfea::cli
