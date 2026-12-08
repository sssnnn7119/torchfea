#include "bindings/mesh_builder.h"
#include "model/elements/reference_cell.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <limits>

namespace torchfea
{
    void MeshBuilder::add_instance(const std::string &p_name, std::span<const double> p_coordinates)
    {
        const size_t count = p_coordinates.size() / 3;
        if (p_name.empty() || p_coordinates.size() % 3 || count > INT32_MAX / 3 - this->m_mesh.m_nodes.size() ||
            !this->m_mesh.m_instance_sizes.emplace(p_name, count).second)
            throw std::invalid_argument("Invalid or duplicate mesh instance " + p_name);
        this->m_mesh.m_instance_order.push_back(p_name);
        this->m_offsets.emplace_back(p_name, this->m_mesh.m_nodes.size());
        for (size_t row = 0; row < p_coordinates.size(); row += 3)
        {
            Point point{p_coordinates[row], p_coordinates[row + 1], p_coordinates[row + 2]};
            for (double coordinate : point)
                if (!std::isfinite(coordinate))
                    throw std::invalid_argument("Nonfinite instance coordinate");
            this->m_mesh.m_nodes.push_back(point);
        }
    }

    void MeshBuilder::add_table(size_t p_instance, const std::string &p_name, const std::string &p_type,
                                std::span<const int32_t> p_indices)
    {
        const auto &[instance, offset] = this->m_offsets.at(p_instance);
        const auto key = this->m_mesh.table_name(instance, p_name);
        const size_t node_count = this->m_mesh.m_instance_sizes.at(instance);
        std::vector<int32_t> indices;
        indices.reserve(p_indices.size());
        for (int32_t local : p_indices)
        {
            if (local < 0 || static_cast<size_t>(local) >= node_count)
                throw std::out_of_range("Invalid local node in " + instance + "/" + p_name);
            indices.push_back(static_cast<int32_t>(offset + local));
        }
        if (p_type.empty())
        {
            if (!this->m_mesh.m_node_sets.emplace(key, std::move(indices)).second)
                throw std::invalid_argument("Duplicate node set " + p_name);
            return;
        }
        const auto &cell = reference_cell(p_type);
        const size_t width = cell.m_coefficients.size();
        if (indices.size() % width)
            throw std::invalid_argument("Incomplete connectivity in " + p_name);
        if (cell.m_dimension == 3)
        {
            if (!this->m_mesh.m_block_types.emplace(key, p_type).second)
                throw std::invalid_argument("Duplicate block " + p_name);
            this->m_mesh.m_block_instances.emplace(key, instance);
            this->m_mesh.m_cells.emplace(key, std::move(indices));
        }
        else
        {
            auto &triangles = this->m_mesh.m_surfaces[key];
            for (size_t start = 0; start < indices.size(); start += width)
                for (const auto &face : cell.m_faces)
                    triangles.push_back(
                        {indices[start + face[0]], indices[start + face[1]], indices[start + face[2]]});
            auto &faces = this->m_mesh.m_surface_cells[key][width];
            faces.insert(faces.end(), indices.begin(), indices.end());
        }
    }

    PlacedMesh MeshBuilder::finish() &&
    {
        return std::move(this->m_mesh);
    }
    std::string MeshBuilder::encode_layout(const PlacedMesh &p_part)
    {
        using Json = nlohmann::json;
        auto regions = Json::object();
        for (const auto &[name, assignments] : p_part.m_regions)
        {
            auto records = Json::array();
            for (const auto &region : assignments)
            {
                auto parameters = Json::array();
                for (const auto &parameter : region.m_parameters)
                {
                    const auto values = parameter.detach().to(at::kCPU, at::kDouble).contiguous();
                    const std::span scalars(values.const_data_ptr<double>(), values.numel());
                    parameters.push_back({parameter.scalar_type() == at::kFloat, values.sizes().vec(),
                                          std::vector<double>(scalars.begin(), scalars.end())});
                }
                records.push_back({region.m_name, region.m_law, region.m_rows, region.m_whole_block,
                                   std::move(parameters)});
            }
            regions[name] = std::move(records);
        }

        auto blocks = Json::array();
        for (const auto &block : p_part.m_element_blocks)
            blocks.push_back({block.m_type, block.m_indices, block.m_first_parameter, block.m_second_parameter,
                              static_cast<int>(block.m_material)});

        return Json{{"name", p_part.m_name},
                    {"instance_sizes", p_part.m_instance_sizes},
                    {"instance_order", p_part.m_instance_order},
                    {"block_types", p_part.m_block_types},
                    {"block_instances", p_part.m_block_instances},
                    {"cells", p_part.m_cells},
                    {"labels", p_part.m_labels},
                    {"densities", p_part.m_densities},
                    {"regions", std::move(regions)},
                    {"element_blocks", std::move(blocks)},
                    {"node_sets", p_part.m_node_sets},
                    {"surface_cells", p_part.m_surface_cells}}.dump();
    }

    PlacedMesh MeshBuilder::decode_layout(const std::string &p_layout, std::span<const Point> p_nodes)
    {
        using Json = nlohmann::json;
        const auto data = Json::parse(p_layout);
        if (p_nodes.size() > std::numeric_limits<int32_t>::max() / 3)
            throw std::invalid_argument("Too many archived mesh nodes");
        for (const auto &node : p_nodes)
            if (std::ranges::any_of(node, [](double p_coordinate) { return !std::isfinite(p_coordinate); }))
                throw std::invalid_argument("Nonfinite archived node coordinate");

        PlacedMesh mesh;
        mesh.m_nodes.assign(p_nodes.begin(), p_nodes.end());
        mesh.m_name = data.at("name").get<std::string>();
        mesh.m_instance_sizes = data.at("instance_sizes").get<decltype(mesh.m_instance_sizes)>();
        mesh.m_instance_order = data.at("instance_order").get<decltype(mesh.m_instance_order)>();
        mesh.m_block_types = data.at("block_types").get<decltype(mesh.m_block_types)>();
        mesh.m_block_instances = data.at("block_instances").get<decltype(mesh.m_block_instances)>();
        mesh.m_cells = data.at("cells").get<decltype(mesh.m_cells)>();
        mesh.m_labels = data.at("labels").get<decltype(mesh.m_labels)>();
        mesh.m_densities = data.at("densities").get<decltype(mesh.m_densities)>();
        mesh.m_node_sets = data.at("node_sets").get<decltype(mesh.m_node_sets)>();
        mesh.m_surface_cells = data.at("surface_cells").get<decltype(mesh.m_surface_cells)>();

        size_t offset = 0;
        std::map<std::string, size_t> offsets;
        for (const auto &name : mesh.m_instance_order)
        {
            if (!offsets.emplace(name, offset).second || mesh.m_instance_sizes.at(name) > p_nodes.size() - offset)
                throw std::invalid_argument("Invalid archived instance range");
            offset += mesh.m_instance_sizes.at(name);
        }
        if (offsets.size() != mesh.m_instance_sizes.size() || (!offsets.empty() && offset != p_nodes.size()))
            throw std::invalid_argument("Incomplete archived mesh");

        const auto check_nodes = [&](const auto &p_indices, size_t p_width, size_t p_start, size_t p_count) {
            if (p_indices.size() % p_width || std::ranges::any_of(p_indices, [&](int32_t p_index) {
                    return p_index < 0 || static_cast<size_t>(p_index) < p_start ||
                           static_cast<size_t>(p_index) - p_start >= p_count;
                }))
                throw std::invalid_argument("Invalid archived mesh connectivity");
        };
        for (const auto &[name, cells] : mesh.m_cells)
        {
            const auto &rule = reference_cell(mesh.block_type(name));
            if (rule.m_dimension != 3)
                throw std::invalid_argument("Archived solid block has a surface cell type");
            if (const auto owner = mesh.m_block_instances.find(name); owner != mesh.m_block_instances.end())
            {
                const auto &instance = owner->second;
                check_nodes(cells, rule.m_coefficients.size(), offsets.at(instance), mesh.m_instance_sizes.at(instance));
            }
            else
                check_nodes(cells, rule.m_coefficients.size(), 0, p_nodes.size());
        }
        for (const auto &[name, indices] : mesh.m_node_sets)
            check_nodes(indices, 1, 0, p_nodes.size());
        for (const auto &[name, groups] : mesh.m_surface_cells)
        {
            auto &triangles = mesh.m_surfaces[name];
            for (const auto &[width, faces] : groups)
            {
                const auto &rule = reference_cell(surface_name(width));
                check_nodes(faces, width, 0, p_nodes.size());
                for (size_t start = 0; start < faces.size(); start += width)
                    for (const auto &face : rule.m_faces)
                        triangles.push_back({faces[start + face[0]], faces[start + face[1]], faces[start + face[2]]});
            }
        }
        for (const auto &record : data.at("element_blocks"))
        {
            auto &block = mesh.m_element_blocks.emplace_back();
            block.m_type = record.at(0).get<std::string>();
            block.m_indices = record.at(1).get<std::vector<int32_t>>();
            block.m_first_parameter = record.at(2).get<std::vector<double>>();
            block.m_second_parameter = record.at(3).get<std::vector<double>>();
            const auto law = record.at(4).get<int>();
            if (law != static_cast<int>(ElementBlock::Material::neo_hookean) &&
                law != static_cast<int>(ElementBlock::Material::linear_elastic))
                throw std::invalid_argument("Unknown archived material law");
            block.m_material = static_cast<ElementBlock::Material>(law);
            const auto width = reference_cell(block.m_type).m_coefficients.size();
            check_nodes(block.m_indices, width, 0, p_nodes.size());
            const size_t count = block.m_indices.size() / width;
            if (count != block.m_first_parameter.size() || count != block.m_second_parameter.size())
                throw std::invalid_argument("Invalid archived element parameters");
        }
        const auto &regions = data.at("regions");
        for (auto entry = regions.begin(); entry != regions.end(); ++entry)
            for (const auto &record : entry.value())
            {
                auto &region = mesh.m_regions[entry.key()].emplace_back();
                region.m_name = record.at(0).get<std::string>();
                region.m_law = record.at(1).get<std::string>();
                region.m_rows = record.at(2).get<std::vector<int32_t>>();
                region.m_whole_block = record.at(3).get<bool>();
                for (const auto &parameter : record.at(4))
                {
                    const auto dtype = parameter.at(0).get<bool>() ? at::kFloat : at::kDouble;
                    auto values = at::tensor(parameter.at(2).get<std::vector<double>>(), at::kDouble).to(dtype);
                    region.m_parameters.push_back(values.reshape(parameter.at(1).get<std::vector<int64_t>>()));
                }
            }
        return mesh;
    }
} // namespace torchfea
