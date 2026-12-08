#pragma once

#include <ATen/core/ivalue.h>

#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace torchfea::detail
{
    /// Reads a NumPy array archive containing numeric arrays, strings and data-only object arrays.
    ///
    /// @param[in] p_path Source NPZ file.
    /// @return Array payloads by key. Scalar object arrays contain the stored object directly.
    std::map<std::string, c10::IValue> load_npz(const std::filesystem::path &p_path);
    /// Writes compressed NumPy arrays, adding the .npz suffix when omitted.
    ///
    /// @param[in] p_path Destination file.
    /// @param[in] p_archive Array payloads by name. Dictionaries and tagged tuples use object arrays.
    void savez_compressed(const std::filesystem::path &p_path,
                          const std::map<std::string, c10::IValue> &p_archive);
} // namespace torchfea::detail
