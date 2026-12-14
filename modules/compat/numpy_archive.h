#pragma once

#include <torch/types.h>

#include <filesystem>

namespace torchfea::compat
{
    /// Reads only the data member of a legacy model, without importing Python classes or source code.
    /// @param[in] p_path NPZ archive containing data.npy and model_hash.npy.
    /// @return Tagged controller record from the object array.
    c10::IValue read_model_data(const std::filesystem::path &p_path);
}  // namespace torchfea::compat
