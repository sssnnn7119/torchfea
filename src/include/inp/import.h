#pragma once

#include "controller.h"
#include "inp/records.h"

#include <memory>

namespace torchfea::inp
{
    /// Converts supported Abaqus geometry and assembly conditions to native model inputs.
    ///
    /// @param[in] p_content Parsed source document, including part, assembly and step records.
    /// @param[in] p_create_instance Imports assembly conditions when true; otherwise registers only parts.
    /// @param[in] p_device Calculation device for prepared runtimes.
    /// @return Controller owning imported parts, assembly and an unconfigured default solver.
    std::unique_ptr<FEAController> import_controller(const RecordList &p_content, bool p_create_instance,
                                                     torch::Device p_device);
}  // namespace torchfea::inp
