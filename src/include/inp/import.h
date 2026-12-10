#pragma once

#include "inp/records.h"

#include <memory>

namespace torchfea
{
    class FEAController;
}

namespace torchfea::inp
{
    /// Imports solid parts and material assignments from the top-level records.
    ///
    /// @param[in] p_content Source INP records.
    /// @param[in] p_create_instance Create an identity-transform instance for each part.
    /// @return Controller owning the imported assembly.
    std::shared_ptr<FEAController> import_controller(const RecordList &p_content, bool p_create_instance);
} // namespace torchfea::inp
