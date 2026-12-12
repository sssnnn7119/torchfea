#pragma once

#include "assembly/assembly.h"

#include <string_view>

namespace torchfea::archive
{
    /// Serializes the definition tree and initial inputs without device caches or solver results.
    ///
    /// @param[in] p_definition Persistent tree used for the next model build.
    /// @return Encoded topology and initial parameter tensors.
    std::string write_definition(const AssemblyDefinition &p_definition);

    /// Reconstructs the assembly definition and its component selections from the model record.
    ///
    /// @param[in] p_data Encoded model definition member.
    /// @return Editable definition tree without models or device caches.
    AssemblyDefinition read_definition(std::string_view p_data);
}  // namespace torchfea::archive
