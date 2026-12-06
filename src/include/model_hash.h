#pragma once
#include "torchfea.h"
#include <array>
#include <span>
#include <string_view>

namespace torchfea
{
    /// Hashes a serialized definition and its load-independent result compatibility form.
    /// @param[in] p_document JSON value tree and serialization metadata provided by the binding.
    /// @param[in] p_arrays Borrowed contiguous arrays referenced by the value tree.
    /// @param[in] p_model Apply the model's field selection and compatibility rules.
    /// @return Strict and compatibility CRC32 values.
    std::array<uint32_t, 2> definition_hash(std::string_view p_document,
                                            std::span<const torchfea_bytes> p_arrays, bool p_model);
}
