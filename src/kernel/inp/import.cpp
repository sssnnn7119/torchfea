#include "inp/import.h"

#include "inp/mesh.h"
#include "inp/text.h"
#include "assembly/boundarys/boundary_condition_rp.h"
#include "assembly/constraints/couple.h"
#include "assembly/loads/pressure.h"
#include "utils/rotation.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/dimension3/c3d6.h"
#include "part/elements/dimension3/c3d8.h"
#include "part/elements/dimension3/c3d10.h"
#include "part/elements/dimension3/c3d15.h"
#include "part/elements/dimension3/c3d20.h"
#include "part/elements/materials/linear_elastic.h"
#include "part/elements/materials/neo_hookean.h"

#include <cmath>
#include <algorithm>
#include <sstream>
#include <tuple>
#include <set>
#include <stdexcept>
#include <utility>

namespace torchfea::inp
{
    namespace
    {
        /// Part-local selections derived from assembly-level boundary, coupling and pressure definitions.
        struct PartSelections
        {
            std::map<std::string, std::vector<int64_t>> m_node_sets;  ///< Derived zero-based node rows.
            std::map<std::string, std::vector<std::pair<std::vector<int64_t>, int64_t>>>
                m_surfaces;  ///< Derived Abaqus face groups.
        };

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
        /// @param[in] p_selections Additional part-local selections resolved from the assembly.
        /// @return Native part inputs with independent coordinates and exclusively owned element blocks.
        std::shared_ptr<torchfea::Part>
        import_part(const Part &p_part, const std::map<std::string, const Material *> &p_materials,
                    const PartSelections &p_selections)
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
            for (const auto &[name, rows] : p_selections.m_node_sets)
            {
                const auto inserted = definition.m_node_sets.emplace(name, rows);
                TORCH_CHECK(inserted.second || inserted.first->second == rows,
                            "Derived node set name collision: ", name);
            }
            for (const auto &[name, faces] : p_selections.m_surfaces)
            {
                TORCH_CHECK(definition.m_surfaces.emplace(name, faces).second,
                            "Derived surface name collision: ", name);
            }
            return std::make_shared<torchfea::Part>(std::move(definition),
                                                    PartParameters(source.get_coordinates()));
        }
        /// Reads one source header option, including options retained as unknown fields by typed records.
        ///
        /// @param[in] p_record Source-preserving keyword record.
        /// @param[in] p_name Lowercase option name.
        /// @return Unquoted option value, empty text for a flag, or no value when absent.
        std::optional<std::string> get_option(const InpRecord &p_record, const std::string &p_name)
        {
            const auto source = p_record.to_text();
            std::string header;
            size_t begin = 0;
            do
            {
                const auto end = source.find('\n', begin);
                const auto line = text::trim(source.substr(begin, end - begin));
                header += line;
                if (line.empty() || line.back() != ',' || end == std::string::npos)
                {
                    break;
                }
                begin = end + 1;
            } while (begin < source.size());
            for (const auto &field : text::_fields(header))
            {
                const auto equal = field.find('=');
                if (text::lower(text::trim(field.substr(0, equal))) == p_name)
                {
                    auto value =
                        equal == std::string::npos ? std::string{} : text::trim(field.substr(equal + 1));
                    if (value.size() >= 2 && value.front() == '"' && value.back() == '"')
                    {
                        value = value.substr(1, value.size() - 2);
                    }
                    return value;
                }
            }
            return {};
        }

        /// Recognizes a positive decimal mesh label in a node or element reference.
        ///
        /// @param[in] p_name Candidate label or selection name.
        /// @return True for nonempty unsigned decimal text.
        bool is_label(const std::string &p_name)
        {
            return !p_name.empty() && p_name.find_first_not_of("0123456789") == std::string::npos;
        }

        /// Resolves part and assembly selections before creating the native owned model.
        class ControllerFromInp
        {
        public:
            /// Borrows a document and collects source part records for deferred conversion.
            ///
            /// @param[in] p_content Parsed document retained until build returns.
            /// @param[in] p_device Calculation device of the resulting controller.
            ControllerFromInp(const RecordList &p_content, const torch::Device p_device)
                : m_content(p_content), m_device(p_device)
            {
                for (const auto *part : p_content.select<Part>())
                {
                    TORCH_CHECK(this->m_parts.emplace(part->m_name, part).second,
                                "Duplicate part: ", part->m_name);
                    auto &rows = this->m_node_rows.try_emplace(part->m_name).first->second;
                    const auto values = labels(Mesh(part->m_content).get_node_labels());
                    for (size_t row = 0; row < values.size(); ++row)
                    {
                        TORCH_CHECK(rows.emplace(values[row], row).second, "Duplicate node label.");
                    }
                }
            }

            /// Imports the assembly and its condition definitions and transfers ownership to a controller.
            ///
            /// @param[in] p_create_instance Enables assembly import; false imports only parts.
            /// @return Controller owning the fully resolved native inputs.
            std::unique_ptr<FEAController> build(const bool p_create_instance)
            {
                if (p_create_instance)
                {
                    this->_read_instances();
                    this->_read_reference_points();
                    this->_read_couplings();
                    this->_read_conditions();
                }
                std::map<std::string, const Material *> materials;
                for (const auto *material : this->m_content.select<Material>())
                {
                    TORCH_CHECK(materials.emplace(material->m_name, material).second,
                                "Duplicate material: ", material->m_name);
                }
                std::map<std::string, std::shared_ptr<torchfea::Part>> parts;
                for (const auto &[name, source] : this->m_parts)
                {
                    parts.emplace(name, import_part(*source, materials,
                                                    this->m_selections.try_emplace(name).first->second));
                }
                TORCH_CHECK(!parts.empty(), "The solver importer needs part-based solid meshes.");
                for (const auto &[name, placement] : this->m_instances)
                {
                    this->m_definition.m_instances.emplace(
                        name, std::pair{std::make_unique<InstanceDefinition>(parts.at(placement.first)),
                                        std::make_unique<InstanceParameters>(placement.second.clone())});
                }
                auto controller = std::make_unique<FEAController>(
                    std::move(this->m_definition), std::move(parts), StaticOptions{}, this->m_device);
                return controller;
            }

        private:
            const RecordList &m_content;                  ///< Borrowed source document.
            const torch::Device m_device;                 ///< Target runtime device.
            const RecordList *m_assembly = nullptr;       ///< Borrowed explicit assembly body, when present.
            std::map<std::string, const Part *> m_parts;  ///< Borrowed part records by name.
            std::map<std::string, std::map<int64_t, int64_t>>
                m_node_rows;  ///< Original part labels to native rows.
            std::map<std::string, std::pair<std::string, InstanceParameters>>
                m_instances;  ///< Part name and placement inputs.
            std::map<int64_t, torch::Tensor>
                m_point_nodes;                             ///< Assembly reference coordinates by node label.
            std::map<int64_t, std::string> m_point_names;  ///< Canonical reference-point names.
            std::map<std::string, PartSelections> m_selections;  ///< Derived part-local selections.
            std::map<std::string, std::vector<std::pair<std::string, std::string>>>
                m_surface_targets;            ///< Resolved pressure targets.
            AssemblyDefinition m_definition;  ///< Exclusive native assembly inputs under construction.

            /// Resolves the source mesh corresponding to an instance.
            ///
            /// @param[in] p_instance Registered instance name.
            /// @return Borrowed mesh view of its source part.
            Mesh _get_mesh(const std::string &p_instance) const
            {
                return Mesh(this->m_parts.at(this->m_instances.at(p_instance).first)->m_content);
            }

            /// Reads explicit placements or creates identity placements for a part-only mesh deck.
            void _read_instances()
            {
                const auto assemblies = this->m_content.select<Assembly>();
                TORCH_CHECK(assemblies.size() <= 1, "One INP assembly is supported.");
                if (assemblies.empty())
                {
                    for (const auto &[name, part] : this->m_parts)
                    {
                        this->m_instances.emplace(name, std::pair{name, InstanceParameters{}});
                    }
                    return;
                }
                this->m_assembly = &assemblies.front()->m_content;
                for (const auto *instance : this->m_assembly->select<Instance>())
                {
                    TORCH_CHECK(this->m_parts.contains(instance->m_part_name),
                                "Unknown instance part: ", instance->m_part_name);
                    const auto transform = instance->get_transform_matrix();
                    const auto matrix = transform.slice(0, 0, 3).slice(1, 0, 3);
                    const auto translation = transform.slice(0, 0, 3).select(1, 3);
                    TORCH_CHECK(transform.isfinite().all().item<bool>(), "Invalid INP instance transform.");
                    TORCH_CHECK(
                        this->m_instances
                            .emplace(instance->m_name,
                                     std::pair{instance->m_part_name,
                                               InstanceParameters(translation,
                                                                  Rotation::from_matrix(matrix).as_rotvec())})
                            .second,
                        "Duplicate instance: ", instance->m_name);
                }
            }

            /// Creates reference points from assembly-level nodes and retains convenient singleton-set names.
            void _read_reference_points()
            {
                if (!this->m_assembly)
                {
                    return;
                }
                const Mesh mesh(*this->m_assembly);
                const auto node_labels = labels(mesh.get_node_labels());
                const auto coordinates = mesh.get_coordinates();
                for (size_t row = 0; row < node_labels.size(); ++row)
                {
                    const auto label = node_labels[row];
                    TORCH_CHECK(label > 0 && this->m_point_nodes.emplace(label, coordinates[row]).second,
                                "Invalid or duplicate assembly node.");
                    auto name = "RP_" + std::to_string(label);
                    for (const auto *selection : mesh.m_node_sets)
                    {
                        if (!selection->m_instance && !selection->m_name.starts_with('_') &&
                            selection->m_members.size() == 1 && is_label(selection->m_members.front()) &&
                            text::integer(selection->m_members.front()) == label)
                        {
                            name = selection->m_name;
                            break;
                        }
                    }
                    TORCH_CHECK(!this->m_instances.contains(name),
                                "Reference point and instance names overlap: ", name);
                    this->m_point_names.emplace(label, name);
                    this->m_definition.m_reference_points.emplace(
                        name, std::pair{std::make_unique<ReferencePointDefinition>(),
                                        std::make_unique<ReferencePointParameters>(coordinates[row])});
                }
            }

            /// Expands node labels, part sets and nested assembly sets to owner-local node references.
            ///
            /// @param[in] p_target Numeric, instance-qualified or assembly-set node reference.
            /// @param[in] p_visiting Assembly-set names currently being expanded.
            /// @return Instance and native row pairs; an empty instance denotes an assembly reference node
            /// label.
            std::vector<std::pair<std::string, int64_t>>
            _get_nodes(const std::string &p_target, std::set<std::string> p_visiting = {}) const
            {
                const auto dot = p_target.find('.');
                if (dot != std::string::npos && this->m_instances.contains(p_target.substr(0, dot)))
                {
                    const auto instance = p_target.substr(0, dot);
                    const auto target = p_target.substr(dot + 1);
                    const auto members = is_label(target)
                                             ? std::vector<int64_t>{text::integer(target)}
                                             : labels(this->_get_mesh(instance).get_node_set_labels(target));
                    std::vector<std::pair<std::string, int64_t>> result;
                    for (const auto label : members)
                    {
                        result.emplace_back(
                            instance, this->m_node_rows.at(this->m_instances.at(instance).first).at(label));
                    }
                    return result;
                }
                if (is_label(p_target))
                {
                    const auto label = text::integer(p_target);
                    TORCH_CHECK(this->m_point_nodes.contains(label), "Unknown assembly node: ", p_target);
                    return {{"", label}};
                }
                TORCH_CHECK(p_visiting.insert(p_target).second, "Cyclic assembly node set: ", p_target);
                std::vector<std::pair<std::string, int64_t>> result;
                bool found = false;
                if (this->m_assembly)
                {
                    for (const auto *block : this->m_assembly->select<Nodes>())
                    {
                        if (block->m_node_set == p_target)
                        {
                            found = true;
                            for (const auto label : labels(block->m_labels))
                            {
                                result.emplace_back("", label);
                            }
                        }
                    }
                    for (const auto *selection : this->m_assembly->select<NodeSet>())
                    {
                        if (selection->m_name != p_target)
                        {
                            continue;
                        }
                        found = true;
                        auto members = selection->m_members;
                        if (selection->m_generate)
                        {
                            members.clear();
                            for (const auto label : labels(selection->get_numeric_labels()))
                            {
                                members.push_back(std::to_string(label));
                            }
                        }
                        for (const auto &member : members)
                        {
                            const auto name =
                                selection->m_instance ? *selection->m_instance + "." + member : member;
                            const auto nodes = this->_get_nodes(name, p_visiting);
                            result.insert(result.end(), nodes.begin(), nodes.end());
                        }
                    }
                }
                if (!found && this->m_instances.size() == 1)
                {
                    return this->_get_nodes(this->m_instances.begin()->first + "." + p_target);
                }
                TORCH_CHECK(found, "Unknown node selection: ", p_target);
                std::sort(result.begin(), result.end());
                result.erase(std::unique(result.begin(), result.end()), result.end());
                return result;
            }

            /// Expands part-qualified references and nested assembly element sets.
            ///
            /// @param[in] p_target Element label or set reference.
            /// @param[in] p_visiting Assembly-set names currently being expanded.
            /// @return Native element labels grouped by instance.
            std::map<std::string, std::vector<int64_t>>
            _get_element_groups(const std::string &p_target, std::set<std::string> p_visiting = {}) const
            {
                const auto dot = p_target.find('.');
                if (dot != std::string::npos && this->m_instances.contains(p_target.substr(0, dot)))
                {
                    const auto instance = p_target.substr(0, dot);
                    const auto target = p_target.substr(dot + 1);
                    auto members = is_label(target)
                                       ? std::vector<int64_t>{text::integer(target)}
                                       : labels(this->_get_mesh(instance).get_element_set_labels(target));
                    for (auto &label : members)
                    {
                        --label;
                    }
                    return {{instance, std::move(members)}};
                }
                TORCH_CHECK(p_visiting.insert(p_target).second, "Cyclic assembly element set: ", p_target);
                std::map<std::string, std::vector<int64_t>> groups;
                bool found = false;
                if (this->m_assembly)
                {
                    for (const auto *selection : this->m_assembly->select<ElementSet>())
                    {
                        if (selection->m_name != p_target)
                        {
                            continue;
                        }
                        found = true;
                        auto members = selection->m_members;
                        if (selection->m_generate)
                        {
                            members.clear();
                            for (const auto label : labels(selection->get_numeric_labels()))
                            {
                                members.push_back(std::to_string(label));
                            }
                        }
                        for (const auto &member : members)
                        {
                            const auto target =
                                selection->m_instance ? *selection->m_instance + "." + member : member;
                            for (const auto &[instance, values] :
                                 this->_get_element_groups(target, p_visiting))
                            {
                                auto &rows = groups.try_emplace(instance).first->second;
                                rows.insert(rows.end(), values.begin(), values.end());
                            }
                        }
                    }
                }
                if (!found && this->m_instances.size() == 1)
                {
                    return this->_get_element_groups(this->m_instances.begin()->first + "." + p_target);
                }
                TORCH_CHECK(found, "Unknown element selection: ", p_target);
                for (auto &[instance, members] : groups)
                {
                    std::sort(members.begin(), members.end());
                    members.erase(std::unique(members.begin(), members.end()), members.end());
                }
                return groups;
            }

            /// Resolves pressure surfaces and creates part-local groups for assembly surfaces.
            ///
            /// @param[in] p_target Part-qualified or assembly-level element surface name.
            /// @return Instance and part-local surface name pairs.
            std::vector<std::pair<std::string, std::string>> _get_surface(const std::string &p_target)
            {
                if (const auto found = this->m_surface_targets.find(p_target);
                    found != this->m_surface_targets.end())
                {
                    return found->second;
                }
                const auto dot = p_target.find('.');
                if (dot != std::string::npos && this->m_instances.contains(p_target.substr(0, dot)))
                {
                    const auto instance = p_target.substr(0, dot);
                    const auto name = p_target.substr(dot + 1);
                    const auto mesh = this->_get_mesh(instance);
                    for (const auto *surface : mesh.m_surfaces)
                    {
                        if (surface->m_name == name && text::upper(surface->m_surface_type) == "ELEMENT")
                        {
                            const std::vector<std::pair<std::string, std::string>> result{{instance, name}};
                            this->m_surface_targets.emplace(p_target, result);
                            return result;
                        }
                    }
                }
                TORCH_CHECK(this->m_assembly, "Unknown pressure surface: ", p_target);
                std::vector<std::pair<std::string, std::string>> result;
                for (const auto *surface : this->m_assembly->select<Surface>())
                {
                    if (surface->m_name != p_target)
                    {
                        continue;
                    }
                    TORCH_CHECK(text::upper(surface->m_surface_type) == "ELEMENT",
                                "Pressure requires an element surface.");
                    for (const auto &entry : surface->m_entries)
                    {
                        const auto face = text::upper(entry.m_face);
                        TORCH_CHECK(face.starts_with('S'), "Expected an Abaqus solid face.");
                        for (auto &[instance, members] : this->_get_element_groups(entry.m_target))
                        {
                            const auto name = "INP:surface:" + p_target + ":" + instance;
                            this->m_selections.try_emplace(this->m_instances.at(instance).first)
                                .first->second.m_surfaces.try_emplace(name)
                                .first->second.emplace_back(std::move(members),
                                                            text::integer(face.substr(1)) - 1);
                            if (std::find(result.begin(), result.end(), std::pair{instance, name}) ==
                                result.end())
                            {
                                result.emplace_back(instance, name);
                            }
                        }
                    }
                }
                TORCH_CHECK(!result.empty(), "Unknown or empty pressure surface: ", p_target);
                this->m_surface_targets.emplace(p_target, result);
                return result;
            }

            /// Expands an Abaqus element surface into its native part-local node rows.
            ///
            /// @param[in] p_instance Instance selecting the shared source mesh.
            /// @param[in] p_surface Resolved part-local surface name.
            /// @return Unique sorted native node rows in the selected faces.
            std::vector<int64_t> _get_surface_nodes(const std::string &p_instance,
                                                    const std::string &p_surface) const
            {
                const auto mesh = this->_get_mesh(p_instance);
                const auto &part_name = this->m_instances.at(p_instance).first;
                std::vector<std::pair<std::vector<int64_t>, int64_t>> faces;
                const auto selections = this->m_selections.find(part_name);
                if (selections != this->m_selections.end() &&
                    selections->second.m_surfaces.contains(p_surface))
                {
                    faces = selections->second.m_surfaces.at(p_surface);
                }
                else
                {
                    for (const auto *surface : mesh.m_surfaces)
                    {
                        if (surface->m_name != p_surface)
                        {
                            continue;
                        }
                        for (const auto &entry : surface->m_entries)
                        {
                            auto members = is_label(entry.m_target)
                                               ? std::vector<int64_t>{text::integer(entry.m_target)}
                                               : labels(mesh.get_element_set_labels(entry.m_target));
                            for (auto &label : members)
                            {
                                --label;
                            }
                            const auto face = text::upper(entry.m_face);
                            TORCH_CHECK(face.starts_with('S'), "Expected an Abaqus solid face.");
                            faces.emplace_back(std::move(members), text::integer(face.substr(1)) - 1);
                        }
                    }
                }
                std::map<int64_t, std::vector<int64_t>> selected;
                for (const auto &[members, face] : faces)
                {
                    for (const auto label : members)
                    {
                        selected.try_emplace(label).first->second.push_back(face);
                    }
                }
                std::set<int64_t> rows;
                std::set<int64_t> found;
                for (const auto *block : mesh.m_elements)
                {
                    const auto metadata = make_element(block->m_element_type, ElementDefinition({}, {}, {}));
                    const auto tables = metadata->get_surface_nodes();
                    const auto block_labels = labels(block->m_labels);
                    const auto connectivity = block->m_connectivity.accessor<int64_t, 2>();
                    for (size_t row = 0; row < block_labels.size(); ++row)
                    {
                        const auto entry = selected.find(block_labels[row] - 1);
                        if (entry == selected.end())
                        {
                            continue;
                        }
                        found.insert(entry->first);
                        for (const auto face : entry->second)
                        {
                            TORCH_CHECK(face >= 0 && face < static_cast<int64_t>(tables.size()),
                                        "Invalid Abaqus face number.");
                            for (const auto node : tables[face])
                            {
                                TORCH_CHECK(node < block->m_connectivity.size(1),
                                            "Invalid solid connectivity width.");
                                rows.insert(this->m_node_rows.at(part_name).at(connectivity[row][node]));
                            }
                        }
                    }
                }
                TORCH_CHECK(found.size() == selected.size(), "Unknown element in coupling surface.");
                return {rows.begin(), rows.end()};
            }

            /// Expands a node or element coupling surface into instance-local node groups.
            ///
            /// @param[in] p_name Assembly surface, part-qualified surface or node-set reference.
            /// @return Unique dependent node rows grouped by instance.
            std::map<std::string, std::vector<int64_t>> _get_coupling_nodes(const std::string &p_name)
            {
                std::vector<std::pair<std::string, int64_t>> nodes;
                bool found = false;
                bool element_surface = false;
                if (this->m_assembly)
                {
                    for (const auto *surface : this->m_assembly->select<Surface>())
                    {
                        if (surface->m_name != p_name)
                        {
                            continue;
                        }
                        found = true;
                        const auto type = text::upper(surface->m_surface_type);
                        TORCH_CHECK(type == "NODE" || type == "ELEMENT",
                                    "Unsupported coupling surface type.");
                        element_surface = type == "ELEMENT";
                        if (!element_surface)
                        {
                            for (const auto &entry : surface->m_entries)
                            {
                                const auto members = this->_get_nodes(entry.m_target);
                                nodes.insert(nodes.end(), members.begin(), members.end());
                            }
                        }
                    }
                }
                const auto dot = p_name.find('.');
                if (!found && dot != std::string::npos && this->m_instances.contains(p_name.substr(0, dot)))
                {
                    const auto instance = p_name.substr(0, dot);
                    for (const auto *surface : this->_get_mesh(instance).m_surfaces)
                    {
                        if (surface->m_name != p_name.substr(dot + 1))
                        {
                            continue;
                        }
                        found = true;
                        const auto type = text::upper(surface->m_surface_type);
                        TORCH_CHECK(type == "NODE" || type == "ELEMENT",
                                    "Unsupported coupling surface type.");
                        element_surface = type == "ELEMENT";
                        if (!element_surface)
                        {
                            for (const auto &entry : surface->m_entries)
                            {
                                const auto members = this->_get_nodes(instance + "." + entry.m_target);
                                nodes.insert(nodes.end(), members.begin(), members.end());
                            }
                        }
                    }
                }
                if (element_surface)
                {
                    std::map<std::string, std::vector<int64_t>> groups;
                    for (const auto &[instance, surface] : this->_get_surface(p_name))
                    {
                        groups.emplace(instance, this->_get_surface_nodes(instance, surface));
                    }
                    return groups;
                }
                if (!found)
                {
                    nodes = this->_get_nodes(p_name);
                }
                std::map<std::string, std::vector<int64_t>> groups;
                for (const auto &[instance, row] : nodes)
                {
                    TORCH_CHECK(!instance.empty(), "A coupling surface must select instance nodes.");
                    groups.try_emplace(instance).first->second.push_back(row);
                }
                for (auto &[name, rows] : groups)
                {
                    std::sort(rows.begin(), rows.end());
                    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
                }
                return groups;
            }

            /// Reads complete rigid kinematic couplings and their assembly reference nodes.
            void _read_couplings()
            {
                if (!this->m_assembly)
                {
                    return;
                }
                const auto &records = this->m_assembly->m_records;
                for (size_t index = 0; index < records.size(); ++index)
                {
                    const auto *coupling = dynamic_cast<const Coupling *>(records[index].get());
                    if (!coupling)
                    {
                        continue;
                    }
                    TORCH_CHECK(!get_option(*coupling, "influence radius"),
                                "Coupling influence-radius filtering is not supported.");
                    size_t next = index + 1;
                    while (next < records.size() && records[next]->get_keyword().empty())
                    {
                        ++next;
                    }
                    TORCH_CHECK(next < records.size() && records[next]->get_keyword() == "KINEMATIC",
                                "Only rigid kinematic couplings are supported.");
                    if (const auto *kinematic = dynamic_cast<const Kinematic *>(records[next].get()))
                    {
                        TORCH_CHECK(kinematic->m_first_dof == 1 && kinematic->m_last_dof >= 3 &&
                                        kinematic->m_last_dof <= 6,
                                    "Partial kinematic coupling is not supported.");
                    }
                    else
                    {
                        std::istringstream source(records[next]->to_text());
                        std::string line;
                        std::getline(source, line);
                        while (std::getline(source, line))
                        {
                            const auto data = text::trim(line);
                            TORCH_CHECK(data.empty() || data.starts_with("**"),
                                        "Unsupported kinematic coupling data.");
                        }
                    }
                    const auto reference = this->_get_nodes(coupling->m_reference_node);
                    TORCH_CHECK(reference.size() == 1 && reference.front().first.empty(),
                                "Coupling reference must select one assembly node.");
                    const auto groups = this->_get_coupling_nodes(coupling->m_surface);
                    TORCH_CHECK(!groups.empty(), "Empty coupling surface.");
                    for (const auto &[instance, rows] : groups)
                    {
                        const auto constraint_name =
                            groups.size() == 1 ? coupling->m_name : coupling->m_name + ":" + instance;
                        const auto name = "INP:coupling:" + constraint_name;
                        this->m_selections.try_emplace(this->m_instances.at(instance).first)
                            .first->second.m_node_sets.emplace(name, rows);
                        this->m_definition.m_constraints.emplace(
                            constraint_name,
                            std::pair{std::make_unique<CoupleDefinition>(
                                          instance, name, this->m_point_names.at(reference.front().second)),
                                      std::make_unique<EmptyParameters>()});
                    }
                }
            }

            /// Applies zero boundary records to a set of prescribed owner-local components.
            ///
            /// @param[in] p_records Root or step records containing boundary updates.
            /// @param[in,out] p_fixed Active instance-row-component triples; empty owners identify reference
            /// nodes.
            void _read_boundaries(const RecordList &p_records,
                                  std::set<std::tuple<std::string, int64_t, int64_t>> &p_fixed) const
            {
                for (const auto &record : p_records.m_records)
                {
                    if (record->get_keyword() != "BOUNDARY")
                    {
                        continue;
                    }
                    const auto *boundary = dynamic_cast<const Boundary *>(record.get());
                    TORCH_CHECK(boundary, "Unsupported boundary data.");
                    const auto operation = text::upper(get_option(*boundary, "op").value_or("MOD"));
                    TORCH_CHECK(operation == "NEW" || operation == "MOD", "Unsupported boundary operation.");
                    if (operation == "NEW")
                    {
                        p_fixed.clear();
                    }
                    for (const auto &value : boundary->m_values)
                    {
                        TORCH_CHECK(value.m_value == 0. && value.m_first_dof >= 1 && value.m_last_dof <= 6 &&
                                        value.m_first_dof <= value.m_last_dof,
                                    "Only zero displacement boundaries are supported.");
                        for (const auto &[instance, row] : this->_get_nodes(value.m_target))
                        {
                            for (auto component = value.m_first_dof; component <= value.m_last_dof;
                                 ++component)
                            {
                                if (instance.empty() || component <= 3)
                                {
                                    p_fixed.emplace(instance, row, component - 1);
                                }
                            }
                        }
                    }
                }
            }

            /// Imports pressure geometry definitions independently of solver-owned target values.
            ///
            /// @param[in] p_records Root or step records containing pressure keywords.
            void _read_loads(const RecordList &p_records)
            {
                for (const auto &record : p_records.m_records)
                {
                    const auto word = record->get_keyword();
                    if (word == "CLOAD" || word == "MPC" || word == "SPRING" || word == "CONTACT" ||
                        word == "CONNECTOR SECTION" || word == "CONTACT PAIR" || word == "TIE" ||
                        word == "EQUATION" || word == "RIGID BODY" || word == "TRANSFORM")
                    {
                        TORCH_CHECK(false, "Unsupported analysis keyword: ", word);
                    }
                    if (word != "DSLOAD" && word != "DLOAD")
                    {
                        continue;
                    }
                    const auto *loads = dynamic_cast<const DistributedLoad *>(record.get());
                    TORCH_CHECK(loads, "Unsupported pressure data.");
                    const auto prefix = "pressure:" + std::string(word) + ":";
                    for (const auto &value : loads->m_values)
                    {
                        TORCH_CHECK(std::isfinite(value.m_magnitude), "Pressure magnitude must be finite.");
                        std::vector<std::pair<std::string, std::string>> targets;
                        if (word == "DSLOAD")
                        {
                            TORCH_CHECK(text::upper(value.m_load_type) == "P",
                                        "Only uniform surface pressure is supported.");
                            targets = this->_get_surface(value.m_target);
                        }
                        else
                        {
                            const auto type = text::upper(value.m_load_type);
                            TORCH_CHECK(type.starts_with('P') && type.size() > 1,
                                        "Only solid-face pressure DLOAD is supported.");
                            for (auto &[instance, members] : this->_get_element_groups(value.m_target))
                            {
                                const auto name = "INP:pressure:" + value.m_target + ":" + type;
                                auto &faces =
                                    this->m_selections.try_emplace(this->m_instances.at(instance).first)
                                        .first->second.m_surfaces.try_emplace(name)
                                        .first->second;
                                if (faces.empty())
                                {
                                    faces.emplace_back(std::move(members), text::integer(type.substr(1)) - 1);
                                }
                                targets.emplace_back(instance, name);
                            }
                        }
                        for (const auto &[instance, surface] : targets)
                        {
                            const auto name =
                                prefix + value.m_target + ":" + value.m_load_type + ":" + instance;
                            this->m_definition.m_loads.try_emplace(
                                name, std::make_unique<PressureDefinition>(instance, surface));
                        }
                    }
                }
            }

            /// Imports the assembly's supported boundaries and load definitions, leaving solver setup to
            /// callers.
            void _read_conditions()
            {
                std::set<std::tuple<std::string, int64_t, int64_t>> fixed;
                this->_read_boundaries(this->m_content, fixed);
                this->_read_loads(this->m_content);
                if (this->m_assembly)
                {
                    this->_read_boundaries(*this->m_assembly, fixed);
                    this->_read_loads(*this->m_assembly);
                }
                bool first_step = true;
                for (const auto *step : this->m_content.select<Step>())
                {
                    auto next_fixed = fixed;
                    this->_read_boundaries(step->m_content, next_fixed);
                    TORCH_CHECK(first_step || next_fixed == fixed,
                                "Changing boundary layouts between steps is not supported.");
                    first_step = false;
                    fixed = std::move(next_fixed);
                    this->_read_loads(step->m_content);
                }
                std::map<std::pair<std::string, int64_t>, std::vector<int64_t>> groups;
                std::map<int64_t, std::vector<int64_t>> point_groups;
                for (const auto &[instance, row, component] : fixed)
                {
                    if (instance.empty())
                    {
                        point_groups.try_emplace(row).first->second.push_back(component);
                    }
                    else
                    {
                        groups.try_emplace(std::pair{instance, component}).first->second.push_back(row);
                    }
                }
                for (const auto &[key, rows] : groups)
                {
                    const auto &[instance, component] = key;
                    const auto name = "INP:boundary:" + instance + ":" + std::to_string(component);
                    this->m_selections.try_emplace(this->m_instances.at(instance).first)
                        .first->second.m_node_sets.emplace(name, rows);
                    this->m_definition.m_boundaries.emplace(
                        name, std::pair{std::make_unique<BoundaryConditionDefinition>(
                                            instance, name, std::vector<int64_t>{component}),
                                        std::make_unique<EmptyParameters>()});
                }
                for (const auto &[label, components] : point_groups)
                {
                    const auto &name = this->m_point_names.at(label);
                    this->m_definition.m_boundaries.emplace(
                        "INP:boundary:" + name,
                        std::pair{std::make_unique<BoundaryConditionRpDefinition>(name, components),
                                  std::make_unique<EmptyParameters>()});
                }
            }
        };
    }  // namespace

    std::unique_ptr<FEAController>
    import_controller(const RecordList &p_content, const bool p_create_instance, const torch::Device p_device)
    {
        return ControllerFromInp(p_content, p_device).build(p_create_instance);
    }
}  // namespace torchfea::inp
