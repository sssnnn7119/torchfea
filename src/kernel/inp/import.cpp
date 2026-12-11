#include "inp/import.h"

#include "inp/mesh.h"
#include "inp/text.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/dimension3/c3d6.h"
#include "part/elements/dimension3/c3d8.h"
#include "part/elements/dimension3/c3d10.h"
#include "part/elements/dimension3/c3d15.h"
#include "part/elements/dimension3/c3d20.h"
#include "part/elements/materials/linear_elastic.h"
#include "part/elements/materials/neo_hookean.h"

#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>

namespace torchfea::inp
{
    namespace
    {
        /// Copies a parsed integer tensor into an STL sequence.
        ///
        /// @param[in] p_values Contiguous CPU int64 labels of any shape.
        /// @return Labels in flattened input order, with independent storage.
        std::vector<int64_t> labels(const torch::Tensor &p_values)
        {
            const auto values = p_values.contiguous().view({-1});
            if (!values.numel())
            {
                return {};
            }
            return {values.data_ptr<int64_t>(), values.data_ptr<int64_t>() + values.numel()};
        }

        /// Imports the supported material law from the last typed property of a material block.
        ///
        /// @param[in] p_material Material record referenced by a solid section.
        /// @return Material inputs using the original Elastic or compressible Neo-Hookean formulas.
        std::shared_ptr<MaterialsBase> import_material(const Material &p_material)
        {
            const auto elastic = p_material.m_content.select<Elastic>();
            if (!elastic.empty())
            {
                return std::make_shared<LinearElastic>(
                    LinearElasticDefinition{},
                    LinearElasticParameters(torch::tensor(elastic.back()->m_young_modulus, torch::kDouble),
                                            torch::tensor(elastic.back()->m_poisson_ratio, torch::kDouble)));
            }
            const auto hyperelastic = p_material.m_content.select<Hyperelastic>();
            if (!hyperelastic.empty() && text::upper(hyperelastic.back()->m_model) == "NEO HOOKE")
            {
                const auto &constants = hyperelastic.back()->m_constants;
                if (constants.size() < 2 || !std::isfinite(constants[0]) || !std::isfinite(constants[1]) ||
                    constants[0] <= 0 || constants[1] <= 0)
                {
                    throw std::invalid_argument(
                        "Compressible Neo-Hookean import requires positive C10 and D1.");
                }
                return std::make_shared<NeoHookean>(
                    NeoHookeanDefinition{},
                    NeoHookeanParameters(torch::tensor(2 * constants[0], torch::kDouble),
                                         torch::tensor(2 / constants[1], torch::kDouble)));
            }
            throw std::invalid_argument("Unsupported solver material '" + p_material.m_name + "'.");
        }

        /// Constructs a solid element block without changing interpolation or integration rules.
        ///
        /// @param[in] p_type Abaqus solid element name.
        /// @param[in] p_definition Owned connectivity, local labels and shared material inputs.
        /// @return Exclusively owned source element block.
        std::unique_ptr<BaseElement> make_element(const std::string &p_type, ElementDefinition p_definition)
        {
            if (p_type == "C3D4")
            {
                return std::make_unique<C3D4>(std::move(p_definition));
            }
            if (p_type == "C3D6")
            {
                return std::make_unique<C3D6>(std::move(p_definition));
            }
            if (p_type == "C3D8")
            {
                return std::make_unique<C3D8>(std::move(p_definition));
            }
            if (p_type == "C3D10")
            {
                return std::make_unique<C3D10>(std::move(p_definition));
            }
            if (p_type == "C3D15")
            {
                return std::make_unique<C3D15>(std::move(p_definition));
            }
            if (p_type == "C3D20")
            {
                return std::make_unique<C3D20>(std::move(p_definition));
            }
            throw std::invalid_argument("Unsupported solver element '" + p_type + "'.");
        }

        /// Converts one part's labels, selections, material partitions and Abaqus face groups.
        ///
        /// @param[in] p_part Parsed part record.
        /// @param[in] p_materials Top-level material records indexed by name.
        /// @return Native part inputs with independent coordinates and exclusively owned element blocks.
        std::shared_ptr<torchfea::Part>
        import_part(const Part &p_part, const std::map<std::string, const Material *> &p_materials)
        {
            const Mesh source(p_part.m_content);
            const auto node_labels = labels(source.get_node_labels());
            if (node_labels.empty())
            {
                throw std::invalid_argument("Part '" + p_part.m_name + "' has no numeric nodes.");
            }
            std::map<int64_t, int64_t> node_rows;
            for (size_t row = 0; row < node_labels.size(); ++row)
            {
                if (node_labels[row] <= 0 || !node_rows.emplace(node_labels[row], row).second)
                {
                    throw std::invalid_argument("Invalid or duplicate node label in part '" + p_part.m_name +
                                                "'.");
                }
            }
            std::map<int64_t, std::pair<std::string, std::vector<int64_t>>> elements;
            for (const auto *block : source.m_elements)
            {
                const auto block_labels = labels(block->m_labels);
                const auto connectivity = block->m_connectivity.accessor<int64_t, 2>();
                for (size_t row = 0; row < block_labels.size(); ++row)
                {
                    std::vector<int64_t> nodes;
                    for (int64_t column = 0; column < block->m_connectivity.size(1); ++column)
                    {
                        nodes.push_back(node_rows.at(connectivity[row][column]));
                    }
                    if (block_labels[row] <= 0 ||
                        !elements
                             .emplace(block_labels[row], std::pair{block->m_element_type, std::move(nodes)})
                             .second)
                    {
                        throw std::invalid_argument("Invalid or duplicate element label in part '" +
                                                    p_part.m_name + "'.");
                    }
                }
            }
            PartDefinition definition;
            std::set<std::string> node_set_names;
            for (const auto *selection : source.m_node_sets)
            {
                node_set_names.insert(selection->m_name);
            }
            for (const auto *block : source.m_node_blocks)
            {
                if (block->m_node_set)
                {
                    node_set_names.insert(*block->m_node_set);
                }
            }
            for (const auto &name : node_set_names)
            {
                std::vector<int64_t> rows;
                for (const auto label : labels(source.get_node_set_labels(name)))
                {
                    rows.push_back(node_rows.at(label));
                }
                definition.m_node_sets.emplace(name, std::move(rows));
            }
            std::set<std::string> element_set_names;
            for (const auto *selection : source.m_element_sets)
            {
                element_set_names.insert(selection->m_name);
            }
            for (const auto *block : source.m_elements)
            {
                if (block->m_element_set)
                {
                    element_set_names.insert(*block->m_element_set);
                }
            }
            for (const auto &name : element_set_names)
            {
                auto members = labels(source.get_element_set_labels(name));
                for (auto &label : members)
                {
                    if (!elements.contains(label))
                    {
                        throw std::invalid_argument("Unknown element label in set '" + name + "'.");
                    }
                    --label;
                }
                definition.m_element_sets.emplace(name, std::move(members));
            }
            std::set<int64_t> assigned;
            std::map<std::string, std::shared_ptr<MaterialsBase>> materials;
            for (size_t section_index = 0; section_index < source.m_sections.size(); ++section_index)
            {
                const auto &section = *source.m_sections[section_index];
                const auto material = materials.try_emplace(section.m_material);
                if (material.second)
                {
                    material.first->second = import_material(*p_materials.at(section.m_material));
                }
                std::map<std::string, std::pair<std::vector<int64_t>, std::vector<std::vector<int64_t>>>>
                    groups;
                for (const auto label : labels(source.get_element_set_labels(section.m_element_set)))
                {
                    const auto &element = elements.at(label);
                    if (!assigned.insert(label).second)
                    {
                        throw std::invalid_argument("Overlapping solid sections in part '" + p_part.m_name +
                                                    "'.");
                    }
                    auto &group = groups.try_emplace(element.first).first->second;
                    group.first.push_back(label - 1);
                    group.second.push_back(element.second);
                }
                for (auto &[type, group] : groups)
                {
                    const auto name =
                        source.m_sections.size() == 1 ? type : type + ":" + std::to_string(section_index);
                    definition.m_elements.emplace(
                        name,
                        make_element(type, ElementDefinition(std::move(group.first), std::move(group.second),
                                                             material.first->second)));
                }
            }
            if (elements.empty() || assigned.size() != elements.size())
            {
                throw std::invalid_argument("Missing solid elements or unassigned sections in part '" +
                                            p_part.m_name + "'.");
            }
            for (const auto *surface : source.m_surfaces)
            {
                if (text::upper(surface->m_surface_type) != "ELEMENT")
                {
                    continue;
                }
                auto &faces = definition.m_surfaces.try_emplace(surface->m_name).first->second;
                for (const auto &entry : surface->m_entries)
                {
                    const auto face_name = text::upper(entry.m_face);
                    if (!face_name.starts_with('S'))
                    {
                        throw std::invalid_argument("Solver import requires numbered solid faces.");
                    }
                    auto members = !entry.m_target.empty() && entry.m_target.find_first_not_of(
                                                                  "0123456789") == entry.m_target.npos
                                       ? std::vector<int64_t>{text::integer(entry.m_target)}
                                       : labels(source.get_element_set_labels(entry.m_target));
                    for (auto &label : members)
                    {
                        if (!elements.contains(label))
                        {
                            throw std::invalid_argument("Unknown element label in surface '" +
                                                        surface->m_name + "'.");
                        }
                        --label;
                    }
                    faces.emplace_back(std::move(members), text::integer(face_name.substr(1)) - 1);
                }
            }
            return std::make_shared<torchfea::Part>(std::move(definition),
                                                    PartParameters(source.get_coordinates()));
        }
    }  // namespace

    std::map<std::string, std::shared_ptr<torchfea::Part>> import_parts(const RecordList &p_content)
    {
        std::map<std::string, const Material *> materials;
        for (const auto *material : p_content.select<Material>())
        {
            if (!materials.emplace(material->m_name, material).second)
            {
                throw std::invalid_argument("Duplicate material '" + material->m_name + "'.");
            }
        }
        std::map<std::string, std::shared_ptr<torchfea::Part>> parts;
        for (const auto *part : p_content.select<Part>())
        {
            if (!parts.emplace(part->m_name, import_part(*part, materials)).second)
            {
                throw std::invalid_argument("Duplicate part '" + part->m_name + "'.");
            }
        }
        if (parts.empty())
        {
            throw std::invalid_argument("The solver importer needs part-based solid meshes.");
        }
        return parts;
    }
}  // namespace torchfea::inp
