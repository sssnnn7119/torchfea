#pragma once

#include "controller.h"

namespace torchfea::compat
{
    /// Imports a Python or C++ NPZ model with its saved loads as a single root step named "legacy".
    /// @param[in] p_path Legacy model archive. The source file is left unchanged.
    /// @param[in] p_devices Worker devices for the new solver. Defaults to one CPU worker.
    /// @return Editable controller without runtime caches or results.
    std::shared_ptr<FEAController> load_legacy_model(const std::filesystem::path &p_path,
                                                     std::vector<torch::Device> p_devices = {});
}  // namespace torchfea::compat
