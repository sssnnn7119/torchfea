#include "inp/import.h"

#include "assembly/boundarys/boundary_condition_rp.h"
#include "assembly/constraints/couple.h"
#include "assembly/loads/body_force.h"
#include "assembly/loads/concentrate_force.h"
#include "assembly/loads/moment.h"
#include "assembly/loads/pressure.h"
#include "assembly/loads/contact.h"
#include "assembly/loads/contact_self.h"
#include "assembly/loads/penalty_dof.h"
#include "assembly/loads/single_dof_joint.h"
#include "assembly/loads/spherical_joint.h"
#include "assembly/loads/spring_rp_point.h"
#include "assembly/loads/spring_rp_rp.h"
#include "inp/mesh.h"
#include "inp/text.h"
#include "part/elements/dimension3/c3d10.h"
#include "part/elements/dimension3/c3d15.h"
#include "part/elements/dimension3/c3d20.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/dimension3/c3d6.h"
#include "part/elements/dimension3/c3d8.h"
#include "part/elements/materials/linear_elastic.h"
#include "part/elements/materials/neo_hookean.h"
#include "utils/rotation.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <tuple>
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
        std::shared_ptr<const MaterialDefinition> import_material(const Material &p_material)
        {
            const auto elastic = p_material.m_content.select<Elastic>();
            if (!elastic.empty())
            {
                return std::make_shared<LinearElasticDefinition>(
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
                return std::make_shared<NeoHookeanDefinition>(
                    NeoHookeanParameters(torch::tensor(2 * constants[0], torch::kDouble),
                                         torch::tensor(2 / constants[1], torch::kDouble)));
            }
            throw std::invalid_argument("Unsupported solver material '" + p_material.m_name + "'.");
        }

        /// Dispatches Abaqus input to the corresponding native solid type.
        ///
        /// @param[in] p_type Abaqus solid element name.
        /// @param[in] p_operation Operation parameterized by the solid model and its definition.
        /// @return Result of the type-specific operation.
        template <class F>
        auto visit_element_type(const std::string &p_type, F p_operation)
        {
            if (p_type == "C3D4")
            {
                return p_operation.template operator()<C3D4, C3D4Definition>();
            }
            if (p_type == "C3D6")
            {
                return p_operation.template operator()<C3D6, C3D6Definition>();
            }
            if (p_type == "C3D8")
            {
                return p_operation.template operator()<C3D8, C3D8Definition>();
            }
            if (p_type == "C3D10")
            {
                return p_operation.template operator()<C3D10, C3D10Definition>();
            }
            if (p_type == "C3D15")
            {
                return p_operation.template operator()<C3D15, C3D15Definition>();
            }
            if (p_type == "C3D20")
            {
                return p_operation.template operator()<C3D20, C3D20Definition>();
            }
            throw std::invalid_argument("Unsupported solver element '" + p_type + "'.");
        }

        /// Indexes the document materials shared by the solid sections of one or more parts.
        ///
        /// @param[in] p_content Document owning the material records.
        /// @return Borrowed material records indexed by their unique names.
        std::map<std::string, const Material *> collect_materials(const RecordList &p_content)
        {
            std::map<std::string, const Material *> materials;
            for (const auto *material : p_content.select<Material>())
            {
                TORCH_CHECK(materials.emplace(material->m_name, material).second,
                            "Duplicate material: ", material->m_name);
            }
            return materials;
        }

        /// Converts one part's labels, selections, material partitions and Abaqus face groups.
        ///
        /// @param[in] p_part Parsed part record.
        /// @param[in] p_materials Top-level material records indexed by name.
        /// @param[in] p_selections Additional part-local selections resolved from the assembly.
        /// @return Native part inputs with independent coordinates and shared element blocks.
        PartDefinition
        convert_part(const Part &p_part, const std::map<std::string, const Material *> &p_materials,
                     const PartSelections &p_selections,
                     std::map<std::string, std::vector<int64_t>> &p_block_labels)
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
            PartDefinition definition{PartParameters(source.get_coordinates())};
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
                definition.set_node_set(std::move(rows), name);
            }
            // Zero-based input labels live only during INP conversion.
            std::map<int64_t, std::pair<std::string, int64_t>> locations;
            std::set<int64_t> assigned;
            for (size_t section_index = 0; section_index < source.m_sections.size(); ++section_index)
            {
                const auto &section = *source.m_sections[section_index];
                const auto material = import_material(*p_materials.at(section.m_material));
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
                    for (size_t row = 0; row < group.first.size(); ++row)
                    {
                        locations.emplace(group.first[row], std::pair{name, static_cast<int64_t>(row)});
                    }
                    p_block_labels.emplace(name, std::move(group.first));
                    visit_element_type(type, [&]<class, class D>() {
                        definition.add_element(D(std::move(group.second), material), name);
                    });
                }
            }
            if (elements.empty() || assigned.size() != elements.size())
            {
                throw std::invalid_argument("Missing solid elements or unassigned sections in part '" +
                                            p_part.m_name + "'.");
            }
            const auto add_surface = [&](const std::string &p_name, const auto &p_groups)
            {
                SurfaceDefinition surface;
                for (const auto &[members, face] : p_groups)
                {
                    std::map<std::string, std::vector<int64_t>> groups;
                    for (const auto label : members)
                    {
                        const auto &[block, row] = locations.at(label);
                        groups[block].push_back(row);
                    }
                    for (auto &[block, rows] : groups)
                    {
                        surface.m_groups.push_back({block, std::move(rows), face});
                    }
                }
                definition.add_surface(std::move(surface), p_name);
            };
            // Repeated *Surface records extend one selection, in file order.
            std::map<std::string, std::vector<std::pair<std::vector<int64_t>, int64_t>>> part_faces;
            for (const auto *surface : source.m_surfaces)
            {
                if (text::upper(surface->m_surface_type) != "ELEMENT")
                {
                    continue;
                }
                auto &faces = part_faces[surface->m_name];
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
            for (const auto &[name, faces] : part_faces)
            {
                add_surface(name, faces);
            }
            for (const auto &[name, rows] : p_selections.m_node_sets)
            {
                const auto &sets = definition.get_node_sets();
                TORCH_CHECK(!sets.contains(name) || sets.at(name) == rows, "Derived node set name collision: ", name);
                definition.set_node_set(rows, name);
            }
            for (const auto &[name, faces] : p_selections.m_surfaces)
            {
                add_surface(name, faces);
            }
            return definition;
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

            explicit ControllerFromInp(const RecordList &p_content)
                : m_content(p_content)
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
                    this->_read_links();
                    this->_read_contacts();
                    this->_read_couplings();
                    this->_read_conditions();
                }
                const auto materials = collect_materials(this->m_content);
                std::map<std::string, std::map<std::string, std::vector<int64_t>>> block_labels;
                const auto &parts = this->m_assembly_def.get_parts();
                for (const auto &[name, source] : this->m_parts)
                {
                    this->m_assembly_def.add_part(convert_part(*source, materials, this->m_selections[name], block_labels[name]), name);
                }
                TORCH_CHECK(!parts.empty() || !this->m_assembly_def.get_reference_points().empty(),
                            "The solver importer needs solid parts or assembly reference points.");
                for (const auto &[name, placement] : this->m_instances)
                {
                    this->m_assembly_def.add_instance(InstanceDefinition(placement.first, placement.second), name);
                }
                // A body-force definition targets one complete solid block.
                for (const auto &selection : this->m_body_selections)
                {
                    for (const auto &[key, selected] : selection)
                    {
                        const auto &instance = key.first;
                        const auto &part_name = this->m_instances.at(instance).first;
                        size_t matched = 0;
                        for (const auto &[name, ids] : block_labels.at(part_name))
                        {
                            const auto count = std::count_if(ids.begin(), ids.end(),
                                [&](const auto label) { return selected.contains(label); });
                            if (count)
                            {
                                TORCH_CHECK(static_cast<size_t>(count) == ids.size(),
                                            "Body force must select complete element blocks: ", name);
                                matched += count;
                                if (!this->m_assembly_def.get_loads().contains("body:" + instance + ":" + name))
                                {
                                    this->m_assembly_def.add_load(BodyForceDefinition(instance, name), "body:" + instance + ":" + name);
                                }
                            }
                        }
                        TORCH_CHECK(matched == selected.size(), "Unknown body force element on ", instance);
                    }
                }
                auto controller = std::make_unique<FEAController>(
                    std::move(this->m_assembly_def));
                return controller;
            }

        private:
            const RecordList &m_content;                  ///< Borrowed source document.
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
            std::set<int64_t> m_fixed_endpoints; ///< Auxiliary fixed nodes generated for point springs.
            std::set<std::tuple<std::string, int64_t, int64_t>> m_penalty_dofs; ///< SPRING1 targets, one-based DOF.
            /// Body-force selections grouped by step, instance and axis before material partitioning.
            std::vector<std::map<std::pair<std::string, std::string>, std::set<int64_t>>> m_body_selections;
            AssemblyDefinition m_assembly_def;  ///< Exclusive native assembly inputs under construction.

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
                    this->m_assembly_def.add_reference_point(
                        ReferencePointDefinition(ReferencePointParameters(coordinates[row])), name);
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
                TORCH_CHECK(this->m_assembly, "Unknown element surface: ", p_target);
                std::vector<std::pair<std::string, std::string>> result;
                for (const auto *surface : this->m_assembly->select<Surface>())
                {
                    if (surface->m_name != p_target)
                    {
                        continue;
                    }
                    TORCH_CHECK(text::upper(surface->m_surface_type) == "ELEMENT",
                                "Expected an element surface.");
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
                    const auto tables = visit_element_type(block->m_element_type, []<class T, class>() {
                        return std::span<const std::span<const int64_t>>(T::m_surface_nodes);
                    });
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

            /// Imports assembly-level springs and ideal connector topology.
            /// Stiffness, target values, anchor coordinates and free directions remain work-condition inputs.
            void _read_links()
            {
                if (!this->m_assembly)
                {
                    return;
                }
                std::map<std::string, const Elements *> sets;
                std::map<int64_t, int64_t> anchors;
                std::set<int64_t> used_anchors;
                for (const auto *element : this->m_assembly->select<Elements>())
                {
                    TORCH_CHECK(element->m_element_set && sets.emplace(*element->m_element_set, element).second,
                                "Each assembly link block needs a distinct element set.");
                }
                for (const auto *mpc : this->m_assembly->select<MultiPointConstraint>())
                {
                    for (const auto &value : mpc->m_values)
                    {
                        TORCH_CHECK(text::upper(value.m_constraint_type) == "BEAM" && value.m_nodes.size() == 2,
                                    "Only BEAM anchors of ideal connectors are supported.");
                        const auto node = text::integer(value.m_nodes[0]);
                        const auto master = text::integer(value.m_nodes[1]);
                        TORCH_CHECK(node != master && this->m_point_names.contains(node) &&
                                        this->m_point_names.contains(master) &&
                                        anchors.emplace(node, master).second,
                                    "Invalid BEAM anchor.");
                    }
                }
                for (const auto *spring : this->m_assembly->select<Spring>())
                {
                    const auto &set = spring->m_element_set;
                    TORCH_CHECK(sets.contains(set) && std::isfinite(spring->m_stiffness) &&
                                    spring->m_stiffness > 0. && !spring->m_second_dof,
                                "Expected a positive linear SPRINGA or SPRING1: ", set);
                    const auto &element = *sets.at(set);
                    sets.erase(set);
                    const bool axial = element.m_element_type == "SPRINGA";
                    TORCH_CHECK((axial && !spring->m_first_dof) ||
                                    (element.m_element_type == "SPRING1" && spring->m_first_dof),
                                "Inconsistent spring type or component: ", set);
                    TORCH_CHECK(element.m_connectivity.size(1) == (axial ? 2 : 1), "Invalid spring nodes.");
                    for (int64_t i = 0; i < element.m_labels.numel(); ++i)
                    {
                        const auto nodes = element.m_connectivity[i];
                        const auto a = nodes[0].item<int64_t>();
                        const auto name =
                            "spring:" + set + ":" + std::to_string(element.m_labels[i].item<int64_t>());
                        if (axial)
                        {
                            const auto b = nodes[1].item<int64_t>();
                            const auto &first = this->m_point_names.at(a);
                            const auto &second = this->m_point_names.at(b);
                            TORCH_CHECK(!this->m_point_nodes.at(a).equal(this->m_point_nodes.at(b)),
                                        "Zero-length SPRINGA: ", set);
                            if (set.starts_with("TF_SPRING_POINT_") && second.starts_with("TF_FIXED_POINT_"))
                            {
                                this->m_fixed_endpoints.insert(b);
                                this->m_assembly_def.add_load(SpringRpPointDefinition(first), name);
                            }
                            else
                            {
                                this->m_assembly_def.add_load(SpringRpRpDefinition(first, second), name);
                            }
                            continue;
                        }
                        const auto instance = element.m_node_instance.value_or("");
                        const auto dof = *spring->m_first_dof;
                        TORCH_CHECK(dof >= 1 && dof <= (instance.empty() ? 6 : 3), "Invalid SPRING1 component.");
                        const auto row = instance.empty()
                                             ? a
                                             : this->m_node_rows.at(this->m_instances.at(instance).first).at(a);
                        const auto target = instance.empty() ? this->m_point_names.at(a) : instance;
                        const auto local = (instance.empty() ? 0 : 3 * row) + dof - 1;
                        this->m_assembly_def.add_load(PenaltyDofDefinition(
                                                target, local, instance.empty() ? "rp" : "instance"), name);
                        this->m_penalty_dofs.emplace(instance, row, dof);
                    }
                }
                std::set<std::string> orientations;
                for (const auto *orientation : this->m_assembly->select<Orientation>())
                {
                    orientations.insert(orientation->m_name);
                }
                for (const auto *section : this->m_assembly->select<ConnectorSection>())
                {
                    const auto &set = section->m_element_set;
                    const auto type = text::upper(section->m_connection_type);
                    TORCH_CHECK(sets.contains(set) &&
                                    (type == "JOIN" || type == "HINGE" || type == "TRANSLATOR") &&
                                    !get_option(*section, "behavior"),
                                "Unsupported connector: ", set);
                    for (const auto &orientation : {section->m_first_orientation, section->m_second_orientation})
                    {
                        TORCH_CHECK(!orientation || orientation->empty() || orientations.contains(*orientation),
                                    "Unknown connector orientation: ", set);
                    }
                    const auto &element = *sets.at(set);
                    sets.erase(set);
                    TORCH_CHECK(element.m_element_type == "CONN3D2" && element.m_connectivity.size(1) == 2,
                                "Expected a two-node connector: ", set);
                    const auto owner = [&](const int64_t p_node) -> const std::string &
                    {
                        const auto it = anchors.find(p_node);
                        if (it == anchors.end())
                        {
                            return this->m_point_names.at(p_node);
                        }
                        TORCH_CHECK(!anchors.contains(it->second), "Chained BEAM anchors are unsupported.");
                        used_anchors.insert(p_node);
                        return this->m_point_names.at(it->second);
                    };
                    for (int64_t i = 0; i < element.m_labels.numel(); ++i)
                    {
                        const auto a = element.m_connectivity[i][0].item<int64_t>();
                        const auto b = element.m_connectivity[i][1].item<int64_t>();
                        const auto &first = owner(a);
                        const auto &second = owner(b);
                        TORCH_CHECK(first != second && this->m_point_nodes.at(a).equal(this->m_point_nodes.at(b)),
                                    "Expected coincident connector endpoints with distinct owners: ", set);
                        const auto name =
                            "joint:" + set + ":" + std::to_string(element.m_labels[i].item<int64_t>());
                        if (type == "JOIN")
                        {
                            this->m_assembly_def.add_load(SphericalJointDefinition(first, second), name);
                        }
                        else
                        {
                            this->m_assembly_def.add_load(SingleDoFJointDefinition(first, second), name);
                        }
                    }
                }
                TORCH_CHECK(sets.empty(), "Assembly element without a supported spring or connector section.");
                TORCH_CHECK(used_anchors.size() == anchors.size(), "BEAM MPC must belong to an ideal connector.");
                for (const auto node : used_anchors)
                {
                    this->m_assembly_def.delete_reference_point(this->m_point_names.at(node));
                }
            }

            /// Restores explicit surface pairs from frictionless hard general contact.
            void _read_contacts()
            {
                const auto contacts = this->m_content.select<GeneralContact>();
                const auto inclusions = this->m_content.select<ContactInclusions>();
                if (contacts.empty() && inclusions.empty())
                {
                    return;
                }
                TORCH_CHECK(contacts.size() == 1 && !inclusions.empty(),
                            "Expected explicit general contact pairs.");
                for (const auto *property : this->m_content.select<SurfaceBehavior>())
                {
                    TORCH_CHECK(text::upper(property->m_pressure_overclosure) == "HARD",
                                "Only hard contact is supported.");
                }
                std::set<std::string> properties;
                for (const auto *interaction : this->m_content.select<SurfaceInteraction>())
                {
                    properties.insert(interaction->m_name);
                }
                for (const auto *assignment : this->m_content.select<ContactPropertyAssignment>())
                {
                    for (const auto &entry : assignment->m_assignments)
                    {
                        TORCH_CHECK(properties.contains(entry.m_interaction),
                                    "Unknown contact property: ", entry.m_interaction);
                    }
                }
                for (const auto *group : inclusions)
                {
                    TORCH_CHECK(!group->m_pairs.empty() && !get_option(*group, "all exterior"),
                                "General contact requires named surfaces.");
                    for (const auto &pair : group->m_pairs)
                    {
                        const auto &a = pair.m_first_surface;
                        const auto &b = pair.m_second_surface.empty() ? a : pair.m_second_surface;
                        const auto first = this->_get_surface(a);
                        const auto second = this->_get_surface(b);
                        TORCH_CHECK(first.size() == 1 && second.size() == 1,
                                    "Each contact surface must belong to one instance.");
                        const auto &[instance1, surface1] = first.front();
                        const auto &[instance2, surface2] = second.front();
                        const auto name = "contact:" + std::min(a, b) + ":" + std::max(a, b);
                        if (first == second)
                        {
                            if (!this->m_assembly_def.get_loads().contains(name))
                            {
                                this->m_assembly_def.add_load(ContactSelfDefinition(instance1, surface1), name);
                            }
                        }
                        else
                        {
                            if (!this->m_assembly_def.get_loads().contains(name))
                            {
                                this->m_assembly_def.add_load(ContactDefinition(instance1, instance2, surface1, surface2), name);
                            }
                        }
                    }
                }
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
                        this->m_assembly_def.add_constraint(CoupleDefinition(
                                          instance, name, this->m_point_names.at(reference.front().second)), constraint_name);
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

            /// Imports load target definitions independently of solver-owned target values.
            ///
            /// @param[in] p_records Root or step records containing load keywords.
            void _read_loads(const RecordList &p_records)
            {
                auto &body = this->m_body_selections.emplace_back();
                for (const auto &record : p_records.m_records)
                {
                    const auto word = record->get_keyword();
                    if (word == "CLOAD")
                    {
                        const auto *loads = dynamic_cast<const ConcentratedLoad *>(record.get());
                        TORCH_CHECK(loads, "Unsupported concentrated load data.");
                        for (const auto &value : loads->m_values)
                        {
                            TORCH_CHECK(value.m_dof >= 1 && value.m_dof <= 6 && std::isfinite(value.m_magnitude),
                                        "Invalid concentrated load.");
                            for (const auto &[instance, label] : this->_get_nodes(value.m_target))
                            {
                                // The force paired with a scalar spring represents k * target.
                                if (this->m_penalty_dofs.contains({instance, label, value.m_dof}))
                                {
                                    continue;
                                }
                                TORCH_CHECK(instance.empty(), "CLOAD requires an assembly reference point.");
                                const auto &point = this->m_point_names.at(label);
                                if (value.m_dof <= 3)
                                {
                                    if (!this->m_assembly_def.get_loads().contains("force:" + point))
                                    {
                                        this->m_assembly_def.add_load(ConcentrateForceDefinition(point), "force:" + point);
                                    }
                                }
                                else
                                {
                                    if (!this->m_assembly_def.get_loads().contains("moment:" + point))
                                    {
                                        this->m_assembly_def.add_load(MomentDefinition(point), "moment:" + point);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    if (&p_records == this->m_assembly &&
                        (dynamic_cast<const MultiPointConstraint *>(record.get()) ||
                         dynamic_cast<const Spring *>(record.get()) ||
                         dynamic_cast<const ConnectorSection *>(record.get())))
                    {
                        continue;
                    }
                    if (&p_records == &this->m_content && (dynamic_cast<const GeneralContact *>(record.get()) ||
                                                           dynamic_cast<const ContactInclusions *>(record.get())))
                    {
                        continue;
                    }
                    if (word == "ELEMENT" && &p_records == this->m_assembly)
                    {
                        TORCH_CHECK(dynamic_cast<const Elements *>(record.get()),
                                    "Invalid assembly element block.");
                    }
                    if (word == "MPC" || word == "SPRING" || word == "CONTACT" || word == "CONTACT INCLUSIONS" ||
                        word == "CONTACT EXCLUSIONS" || word == "FRICTION" || word == "CONNECTOR SECTION" ||
                        word == "CONTACT PAIR" || word == "TIE" || word == "EQUATION" || word == "RIGID BODY" ||
                        word == "TRANSFORM")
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
                        TORCH_CHECK(std::isfinite(value.m_magnitude), "Load magnitude must be finite.");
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
                            if (type == "BX" || type == "BY" || type == "BZ")
                            {
                                for (const auto &[instance, members] : this->_get_element_groups(value.m_target))
                                {
                                    body[{instance, type}].insert(members.begin(), members.end());
                                }
                                continue;
                            }
                            TORCH_CHECK(type.starts_with('P') && type.size() > 1,
                                        "Expected BX, BY, BZ or a solid-face pressure DLOAD.");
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
                            if (!this->m_assembly_def.get_loads().contains(name))
                            {
                                this->m_assembly_def.add_load(PressureDefinition(instance, surface), name);
                            }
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
                for (const auto node : this->m_fixed_endpoints)
                {
                    for (int64_t axis = 0; axis < 3; ++axis)
                    {
                        TORCH_CHECK(fixed.erase({"", node, axis}), "Missing fixed spring endpoint translation.");
                    }
                    this->m_assembly_def.delete_reference_point(this->m_point_names.at(node));
                }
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
                    this->m_assembly_def.add_boundary(BoundaryConditionDefinition(
                                            instance, name, std::vector<int64_t>{component}), name);
                }
                for (const auto &[label, components] : point_groups)
                {
                    const auto &name = this->m_point_names.at(label);
                    this->m_assembly_def.add_boundary(BoundaryConditionRpDefinition(name, components), "INP:boundary:" + name);
                }
            }
        };
    }  // namespace

    PartDefinition import_part(const RecordList &p_content, const std::string &p_name)
    {
        const Part *selected = nullptr;
        for (const auto *part : p_content.select<Part>())
        {
            if (part->m_name == p_name)
            {
                TORCH_CHECK(!selected, "Duplicate part: ", p_name);
                selected = part;
            }
        }
        if (!selected)
        {
            throw std::out_of_range("Unknown INP part: " + p_name);
        }
        std::map<std::string, std::vector<int64_t>> block_labels;
        return convert_part(*selected, collect_materials(p_content), {}, block_labels);
    }

    std::unique_ptr<FEAController>
    import_controller(const RecordList &p_content, const bool p_create_instance)
    {
        return ControllerFromInp(p_content).build(p_create_instance);
    }
}  // namespace torchfea::inp
