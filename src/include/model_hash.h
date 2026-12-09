#pragma once

#include "interfaces.h"

namespace torchfea
{
    /// Computes the Python CRC32 check code for an identity tree.
    ///
    /// @param[in] p_value Scalar, array, sequence or mapping to checksum.
    /// @return Eight lowercase hexadecimal digits.
    std::string stable_hash(const c10::IValue &p_value);
    /// Hashes the model structure independently of work conditions and solver settings or state.
    ///
    /// @param[in] p_controller Model supplying its current serialized definition.
    /// @return Model identity excluding BaseLoad parameters, BaseObj enabled flags and the solver.
    std::string controller_model_hash(const Serializable &p_controller);
} // namespace torchfea
