#include "part/elements/base.h"

#include "serialization/archive.h"

#include <algorithm>

namespace torchfea
{
    ElementDefinition::Registry &ElementDefinition::_registry()
    {
        static Registry readers;
        return readers;
    }

    std::shared_ptr<const ElementDefinition> ElementDefinition::deserialize(archive::Reader &p_in)
    {
        return p_in.read(ElementDefinition::_registry());
    }

    std::string ElementDefinition::add_material(std::shared_ptr<const MaterialDefinition> p_definition,
                                                std::string p_name,
                                                std::optional<std::vector<int64_t>> p_element_indices)
    {
        TORCH_CHECK(p_definition, "Missing material definition.");
        if (p_name.empty())
        {
            std::size_t index = 0;
            do
            {
                p_name = "material_" + std::to_string(index++);
            } while (this->m_materials_def.contains(p_name));
        }
        TORCH_CHECK(!this->m_materials_def.contains(p_name), "Duplicate material: ", p_name);
        if (p_element_indices)
        {
            auto &rows = *p_element_indices;
            std::sort(rows.begin(), rows.end());
            rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
            TORCH_CHECK(rows.empty() || (rows.front() >= 0 && static_cast<size_t>(rows.back()) < this->m_elems.size()),
                        "Invalid local material row in ", p_name);
            this->m_material_element_indices.emplace(p_name, std::move(rows));
        }
        this->m_materials_def.emplace(p_name, std::move(p_definition));
        return p_name;
    }

    BaseElement::~BaseElement() = default;
} // namespace torchfea
