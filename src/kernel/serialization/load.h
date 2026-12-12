#pragma once

#include "archive.h"

namespace torchfea::archive
{
    /// @param[out] p_out Model record.
    /// @param[in] p_load Persistent selection and search controls.
    void write_load(Writer &p_out, const LoadDefinition &p_load);

    /// @param[in,out] p_in Model record at the next load type.
    /// @return Concrete definition without worker or device state.
    std::shared_ptr<const LoadDefinition> read_load(Reader &p_in);

    /// @param[out] p_out Work-condition record.
    /// @param[in] p_parameters Absolute target values.
    void write_parameters(Writer &p_out, const LoadParameters &p_parameters);

    /// @param[in,out] p_in Work-condition record at the next parameter type.
    /// @return Detached target inputs on CPU.
    std::shared_ptr<const LoadParameters> read_parameters(Reader &p_in);
} // namespace torchfea::archive
