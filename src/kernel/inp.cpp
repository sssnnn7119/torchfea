#include "inp.h"
#include "io/inp_document.h"
#include "io/inp_views.h"
#include "controller.h"
#include "bindings/mesh_builder.h"
#include "model/elements/reference_cell.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace torchfea
{
    namespace
    {
        using Json = nlohmann::json;
        using Sets = std::map<std::string, std::vector<int>>;
        struct Material
        {
            ElementBlock::Material m_law;
            double m_first, m_second, m_source_first, m_source_second;
        };
        struct PartInput
        {
            PlacedMesh m_part;
            std::unordered_map<int, int> m_node_rows, m_element_rows;
            std::vector<std::pair<std::string, size_t>> m_cells;
            Json m_node_sets = Json::array(), m_element_sets = Json::array();
            std::map<std::string, std::vector<std::pair<std::string, int>>> m_surfaces;
            std::vector<std::pair<std::string, std::string>> m_sections;
        };
        /// Checks that an Abaqus label fits the kernel's positive 32-bit index domain.
        int label(const Json &p_v)
        {
            const auto value = p_v.get<int64_t>();
            if (value < 1 || value > INT32_MAX)
                throw std::invalid_argument("Expected a positive 32-bit INP label");
            return static_cast<int>(value);
        }

        /// Appends one typed keyword to the geometry of its enclosing part.
        void add_record(PartInput &p_input, const std::string &p_type, const Json &p_a)
        {
            auto &part = p_input.m_part;
            if (p_type == "Nodes")
            {
                auto ids = Json::array();
                for (size_t i = 0; i < p_a.at(0).size(); ++i)
                {
                    const int id = label(p_a[0][i]);
                    if (part.m_nodes.size() >= size_t(INT32_MAX) / 3)
                        throw std::length_error("Mesh exceeds 32-bit DOF indexing");
                    if (!p_input.m_node_rows.emplace(id, part.m_nodes.size()).second)
                        throw std::invalid_argument("Duplicate node label");
                    part.m_nodes.push_back(p_a.at(1).at(i).get<Point>());
                    if (!p_a.at(2).is_null())
                        ids.push_back(std::to_string(id));
                }
                if (!p_a.at(2).is_null())
                    p_input.m_node_sets.push_back({p_a[2], std::move(ids), false});
            }
            else if (p_type == "Elements")
            {
                const auto cell_type = p_a.at(0).get<std::string>();
                const auto &rule = reference_cell(cell_type);
                if (rule.m_dimension != 3)
                    throw std::invalid_argument("Expected a solid element");
                auto &cells = part.m_cells[cell_type];
                auto ids = Json::array();
                for (size_t i = 0; i < p_a.at(1).size(); ++i)
                {
                    const int id = label(p_a[1][i]);
                    if (!p_input.m_element_rows.emplace(id, p_input.m_cells.size()).second)
                        throw std::invalid_argument("Duplicate element");
                    const auto &row = p_a.at(2).at(i);
                    if (row.size() != rule.m_coefficients.size())
                        throw std::invalid_argument("Incorrect node count for " + cell_type);
                    p_input.m_cells.emplace_back(cell_type, cells.size());
                    part.m_labels[cell_type].push_back(id - 1);
                    for (const auto &node : row)
                        cells.push_back(label(node));
                    if (!p_a.at(3).is_null())
                        ids.push_back(std::to_string(id));
                }
                if (!p_a.at(3).is_null())
                    p_input.m_element_sets.push_back({p_a[3], std::move(ids), false});
            }
            else if (p_type == "NodeSet" || p_type == "ElementSet")
                (p_type == "NodeSet" ? p_input.m_node_sets : p_input.m_element_sets)
                    .push_back({p_a.at(0), p_a.at(1), p_a.at(2)});
            else if (p_type == "SolidSection")
                p_input.m_sections.emplace_back(p_a.at(0), p_a.at(1));
            else if (p_type == "Surface" && p_a.at(1) == "ELEMENT")
            {
                for (const auto &r : p_a.at(2))
                {
                    const std::string face = r.at(1);
                    if (face.size() != 2 || (face[0] != 's' && face[0] != 'S') || face[1] < '1' ||
                        face[1] > '6')
                        throw std::invalid_argument("Invalid solid face " + face);
                    p_input.m_surfaces[p_a.at(0).get<std::string>()].emplace_back(r.at(0), face[1] - '1');
                }
            }
        }

        /// Resolves connectivity, surfaces and solid sections to the solver's part storage.
        void finish_part(PartInput &p_input, const std::map<std::string, Material> &p_materials,
                         std::map<std::string, double> &p_densities,
                         std::optional<std::reference_wrapper<Json>> p_editable)
        {
            auto &part = p_input.m_part;
            const auto &cells = p_input.m_cells;
            const auto &element_rows = p_input.m_element_rows;
            const auto &sections = p_input.m_sections;
            auto elsets = inp_mesh_sets(p_input.m_element_sets);
            if (part.m_nodes.empty() || cells.empty())
                throw std::invalid_argument("Incomplete solid mesh in " + part.m_name);
            for (auto &[type, indices] : part.m_cells)
                for (auto &id : indices)
                    id = p_input.m_node_rows.at(id);
            for (const auto &[name, ids] : inp_mesh_sets(p_input.m_node_sets))
            {
                auto &rows = part.m_node_sets[name];
                for (auto id : ids)
                    rows.push_back(p_input.m_node_rows.at(id));
            }
            Json faces = Json::object();
            for (const auto &[name, entries] : p_input.m_surfaces)
            {
                for (const auto &[target, side] : entries)
                {
                    std::vector<int> ids;
                    if (elsets.contains(target))
                        ids = elsets.at(target);
                    else
                    {
                        size_t end = 0;
                        const int id = std::stoi(target, &end);
                        if (end != target.size() || id <= 0)
                            throw std::invalid_argument("Unknown surface target " + target);
                        ids.push_back(id);
                    }
                    for (int &id : ids)
                    {
                        const auto &[type, start] = cells.at(element_rows.at(id));
                        const auto &indices = part.m_cells.at(type);
                        const auto &face = reference_cell(type).m_faces.at(side);
                        auto &surface = part.m_surface_cells[name][face.size()];
                        for (int local : face)
                            surface.push_back(indices[start + local]);
                        for (const auto &tri : reference_cell(surface_name(face.size())).m_faces)
                            part.m_surfaces[name].push_back({indices[start + face[tri[0]]],
                                                             indices[start + face[tri[1]]],
                                                             indices[start + face[tri[2]]]});
                        --id;
                    }
                    if (p_editable)
                        faces[name].push_back({std::move(ids), side});
                }
            }
            std::vector<std::optional<Material>> assigned(cells.size());
            for (size_t section = 0; section < sections.size(); ++section)
            {
                const auto &[region, name] = sections[section];
                const auto &law = p_materials.at(name);
                std::map<std::string, std::vector<int32_t>> rows;
                for (auto label : elsets.at(region))
                {
                    const auto index = element_rows.at(label);
                    if (assigned[index])
                        throw std::invalid_argument("Overlapping solid sections in " + part.m_name);
                    assigned[index] = law;
                    const auto &[type, start] = cells[index];
                    const auto local = start / reference_cell(type).m_coefficients.size();
                    rows[type].push_back(local);
                    auto &density = part.m_densities[type];
                    density.resize(part.m_labels.at(type).size());
                    density[local] = p_densities[name];
                }
                for (auto &[type, selected] : rows)
                {
                    std::sort(selected.begin(), selected.end());
                    const bool linear = law.m_law == ElementBlock::Material::linear_elastic;
                    const auto dtype = linear ? at::kDouble : at::kFloat;
                    part.m_regions[type].push_back({"material-" + std::to_string(section),
                                                    linear ? "LinearElastic" : "NeoHookean",
                                                    std::move(selected),
                                                    {at::tensor({law.m_source_first}, dtype),
                                                     at::tensor({law.m_source_second}, dtype)}});
                }
            }
            std::map<std::pair<std::string, ElementBlock::Material>, size_t> groups;
            for (size_t row = 0; row < assigned.size(); ++row)
            {
                if (!assigned[row])
                    throw std::invalid_argument("Missing solid section");
                const auto &law = *assigned[row];
                const auto &[type, start] = cells[row];
                const auto [group, added] =
                    groups.try_emplace(std::make_pair(type, law.m_law), part.m_element_blocks.size());
                if (added)
                {
                    auto &block = part.m_element_blocks.emplace_back();
                    block.m_type = type;
                    block.m_material = law.m_law;
                }
                auto &block = part.m_element_blocks[group->second];
                const auto first = part.m_cells.at(type).begin() + start;
                block.m_indices.insert(block.m_indices.end(), first,
                                       first + reference_cell(type).m_coefficients.size());
                block.m_first_parameter.push_back(law.m_first);
                block.m_second_parameter.push_back(law.m_second);
            }

            if (p_editable)
            {
                for (auto &[name, ids] : elsets)
                    for (auto &id : ids)
                        --id;
                Json blocks = Json::array();
                for (const auto &[type, conn] : part.m_cells)
                {
                    Json regions = Json::array();
                    for (const auto &r : part.m_regions.at(type))
                        regions.push_back({r.m_name, r.m_law, r.m_rows, r.m_parameters[0].item<double>(),
                                           r.m_parameters[1].item<double>()});
                    blocks.push_back({type, part.m_labels.at(type), conn,
                                      reference_cell(type).m_coefficients.size(), part.m_densities.at(type),
                                      std::move(regions)});
                }
                p_editable->get().push_back({part.m_name, part.m_nodes, part.m_node_sets, std::move(elsets),
                                             std::move(faces), std::move(blocks)});
            }
        }

        /// Imports material declarations and typed part records for native and language-binding callers.
        /// @param[in] p_text Source INP bytes.
        /// @param[in,out] p_editable Optional array for the editable part definitions.
        /// @return Mesh parts in name order.
        std::vector<PlacedMesh> import_parts(std::string_view p_text, std::optional<std::reference_wrapper<Json>> p_editable)
        {
            std::vector<PartInput> inputs;
            PartInput flat_mesh;
            flat_mesh.m_part.m_name = "Global";
            std::map<std::string, Material> materials;
            std::map<std::string, double> densities;
            std::string material;
            std::optional<std::reference_wrapper<PartInput>> active;
            for (const auto &[begin, middle, end] : inp_records(p_text))
            {
                const auto r =
                    inp_keyword(p_text.substr(begin, middle - begin), p_text.substr(middle, end - middle));
                const auto &word = r.at(0), &type = r.at(1), &a = r.at(2);
                if (type == "PartDefinition")
                {
                    if (active)
                        throw std::invalid_argument("Nested INP parts");
                    auto &part = inputs.emplace_back();
                    part.m_part.m_name = a.at(0);
                    active = part;
                }
                else if (word == "END PART")
                    active.reset();
                else if (type == "MaterialDefinition")
                    material = a.at(0);
                else if (type == "Elastic")
                {
                    const double young = a.at(0), nu = a.at(1);
                    materials[material] = {ElementBlock::Material::linear_elastic,
                                           young * nu / ((1 + nu) * (1 - 2 * nu)), young / (2 * (1 + nu)),
                                           young, nu};
                }
                else if (type == "Hyperelastic" && a.at(0) == "NEO HOOKE")
                {
                    const double mu = static_cast<float>(2 * a.at(2).at(0).get<double>()),
                                 kappa = static_cast<float>(2 / a.at(2).at(1).get<double>());
                    if (!(mu > 0 && kappa > 0 && std::isfinite(mu) && std::isfinite(kappa)))
                        throw std::invalid_argument("Invalid Neo-Hookean constants for " + material);
                    materials[material] = {ElementBlock::Material::neo_hookean, mu, kappa, mu, kappa};
                }
                else if (type == "Density")
                    densities[material] = a.at(0);
                else if (active || inputs.empty())
                {
                    auto &part = active ? active->get() : flat_mesh;
                    if (type == "RawRecord" && (word == "NODE" || word == "ELEMENT"))
                        throw std::invalid_argument("Unsupported numerical data in " +
                                                    word.get<std::string>() + " in " + part.m_part.m_name);
                    if (!active && type == "Elements" &&
                        (a.at(0) == "SPRING1" || a.at(0) == "SPRINGA" || a.at(0) == "CONN3D2"))
                        continue;
                    add_record(part, type.get_ref<const std::string &>(), a);
                }
            }
            if (inputs.empty() && !flat_mesh.m_cells.empty())
                inputs.push_back(std::move(flat_mesh));
            if (inputs.empty())
                throw std::invalid_argument("The solver importer needs a solid mesh");
            std::vector<PlacedMesh> parts;
            for (auto &input_part : inputs)
            {
                finish_part(input_part, materials, densities, p_editable);
                parts.push_back(std::move(input_part.m_part));
            }
            std::sort(parts.begin(), parts.end(),
                      [](const PlacedMesh &p_a, const PlacedMesh &p_b)
                      { return p_a.m_name < p_b.m_name; });
            return parts;
        }
    } // namespace
    FEA_INP FEA_INP::read(const std::filesystem::path &p_path)
    {
        std::ifstream stream(p_path, std::ios::binary);
        if (!stream)
            throw std::runtime_error("Cannot read " + p_path.string());
        return {std::string(std::istreambuf_iterator<char>(stream), {})};
    }

    FEAController FEA_INP::to_controller() const
    {
        auto parts = import_parts(this->m_text, std::nullopt);
        FEAController controller;
        if (parts.size() == 1)
        {
            auto part = std::make_shared<PlacedMesh>(std::move(parts.front()));
            controller.m_assembly.m_placed_mesh = std::move(part);
            return controller;
        }
        MeshBuilder builder;
        for (size_t index = 0; index < parts.size(); ++index)
        {
            const auto &part = parts[index];
            std::vector<double> coordinates;
            coordinates.reserve(3 * part.m_nodes.size());
            for (const auto &point : part.m_nodes)
                coordinates.insert(coordinates.end(), point.begin(), point.end());
            builder.add_instance(part.m_name, coordinates);
            for (const auto &[type, cells] : part.m_cells)
                builder.add_table(index, type, type, cells);
            for (const auto &[name, nodes] : part.m_node_sets)
                builder.add_table(index, name, "", nodes);
            for (const auto &[name, faces] : part.m_surface_cells)
                for (const auto &[width, indices] : faces)
                    builder.add_table(index, name, surface_name(width), indices);
        }
        auto mesh = std::make_shared<PlacedMesh>(std::move(builder).finish());
        for (auto &part : parts)
            for (auto &[type, regions] : part.m_regions)
            {
                const auto key = mesh->table_name(part.m_name, type);
                controller.m_assembly.m_material_overrides.emplace(key, std::move(regions));
                mesh->m_labels.emplace(key, std::move(part.m_labels.at(type)));
                mesh->m_densities.emplace(key, std::move(part.m_densities.at(type)));
            }
        controller.m_assembly.m_placed_mesh = std::move(mesh);
        return controller;
    }
    std::string FEA_INP::editable_parts() const
    {
        auto parts = Json::array();
        import_parts(this->m_text, std::ref(parts));
        return parts.dump();
    }
} // namespace torchfea
