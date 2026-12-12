#pragma once

#include "controller.h"
#include "inp/records.h"

#include <memory>
#include <string>

namespace torchfea::inp
{
    /// Converts one named part and resolves its solid sections against document materials.
    ///
    /// @param[in] p_content Parsed document containing part and material records.
    /// @param[in] p_name Exact part name.
    /// @return An editable part definition independent of the document.
    std::shared_ptr<PartDefinition> import_part(const RecordList &p_content, const std::string &p_name);

    /// Converts supported Abaqus geometry and assembly conditions to native model inputs.
    ///
    /// @param[in] p_content Parsed source document, including part, assembly and step records.
    /// @param[in] p_create_instance Imports assembly conditions when true; otherwise registers only parts.
    /// @return Controller owning the assembly with its imported parts and an unconfigured default solver.
    std::unique_ptr<FEAController> import_controller(const RecordList &p_content, bool p_create_instance);
}  // namespace torchfea::inp
