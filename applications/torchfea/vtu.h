#pragma once

#include <filesystem>

namespace torchfea
{
    class Assembly;
    struct StaticResult;
}

namespace torchfea::cli
{
    /// Exports the placed reference mesh and fields at one accepted equilibrium.
    ///
    /// @param[in] p_path Output unstructured grid.
    /// @param[in] p_assembly CPU assembly prepared once for all exported steps.
    /// @param[in] p_result Accepted solution with CPU displacements.
    void write_vtu(const std::filesystem::path &p_path, const Assembly &p_assembly, const StaticResult &p_result);
} // namespace torchfea::cli
