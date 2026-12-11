#pragma once

#include "inp/records.h"
#include "part/part.h"

#include <map>
#include <memory>
#include <string>

namespace torchfea::inp
{
    /// Converts part-based solid meshes and their section materials to native model inputs.
    ///
    /// @param[in] p_content Document records containing parts and referenced material definitions.
    /// @return Named CPU float64 parts; node rows are zero-based and element labels are Abaqus labels minus
    /// one.
    std::map<std::string, std::shared_ptr<torchfea::Part>> import_parts(const RecordList &p_content);
}  // namespace torchfea::inp
