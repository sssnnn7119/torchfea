#pragma once

#include "interfaces.h"

namespace torchfea
{
    /// Computes the Python CRC32 check code for an identity tree.
    ///
    /// @param[in] p_value Scalar, array, sequence or mapping to checksum.
    /// @return Eight lowercase hexadecimal digits.
    std::string stable_hash(const c10::IValue &p_value);
    /// Hashes the persistent model definition independently of runtime caches.
    ///
    /// @param[in] p_controller Model supplying its current serialized definition.
    /// @return Strict model identity.
    std::string controller_model_hash(const Serializable &p_controller);
    /// Hashes the definition while ignoring the numerical parameters of BaseLoad objects.
    ///
    /// @param[in] p_controller Model supplying its current serialized definition.
    /// @return Result compatibility identity.
    std::string controller_result_compatibility_hash(const Serializable &p_controller);
} // namespace torchfea
