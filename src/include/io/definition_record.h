#pragma once

#include <string>
#include <vector>

namespace torchfea
{
    /// Declares the native fields and persistence rules inherited by an archived model class.
    struct DefinitionSchema
    {
        std::vector<std::string> m_native;
        std::vector<std::string> m_selected;
        std::vector<std::string> m_excluded;
        bool m_base_object = false;
        bool m_load = false;
        bool m_exact_fields = false;
    };

    /// Resolves the base-first archive tag and any application-defined field overrides.
    DefinitionSchema definition_schema(const std::string &p_tag,
                                       const std::vector<std::string> &p_selected = {},
                                       const std::vector<std::string> &p_excluded = {});
}
