#pragma once

#include "serialization/archive.h"

namespace torchfea::archive
{
    /// Appends the load type and its geometric targets to the model record.
    ///
    /// @param[in,out] p_out Model record.
    /// @param[in] p_load Persistent selection and search controls.
    void write_load(Writer &p_out, const LoadDefinition &p_load);

    /// Consumes a load type tag and reconstructs the corresponding target definition.
    ///
    /// @param[in,out] p_in Model record at the next load type.
    /// @return Concrete definition without worker or device state.
    std::shared_ptr<const LoadDefinition> read_load(Reader &p_in);

    /// Appends the concrete load parameter type and its tensor fields to the work condition.
    ///
    /// @param[in,out] p_out Work-condition record.
    /// @param[in] p_parameters Absolute target values.
    void write_parameters(Writer &p_out, const LoadParameters &p_parameters);

    /// Consumes one typed parameter record and restores its detached load targets.
    ///
    /// @param[in,out] p_in Work-condition record at the next parameter type.
    /// @return Detached target inputs on CPU.
    std::shared_ptr<const LoadParameters> read_parameters(Reader &p_in);
} // namespace torchfea::archive
