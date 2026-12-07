#include "bindings/mesh_builder.h"
#include "model/elements/reference_cell.h"
#include <cmath>
#include <iomanip>
#include <sstream>

namespace torchfea
{
    void MeshBuilder::add_instance(const std::string &p_name, std::span<const double> p_coordinates)
    {
        const size_t count = p_coordinates.size() / 3;
        if (p_name.empty() || p_coordinates.size() % 3 || count > INT32_MAX / 3 - m_mesh.m_nodes.size() ||
            !m_mesh.m_instance_sizes.emplace(p_name, count).second)
            throw std::invalid_argument("Invalid or duplicate mesh instance " + p_name);
        m_mesh.m_instance_order.push_back(p_name);
        m_offsets.emplace_back(p_name, m_mesh.m_nodes.size());
        for (size_t row = 0; row < p_coordinates.size(); row += 3)
        {
            Point point{p_coordinates[row], p_coordinates[row + 1], p_coordinates[row + 2]};
            for (double coordinate : point)
                if (!std::isfinite(coordinate))
                    throw std::invalid_argument("Nonfinite instance coordinate");
            m_mesh.m_nodes.push_back(point);
        }
    }

    void MeshBuilder::add_table(size_t p_instance, const std::string &p_name, const std::string &p_type,
                                std::span<const int32_t> p_indices)
    {
        const auto &[instance, offset] = m_offsets.at(p_instance);
        const auto key = m_mesh.table_name(instance, p_name);
        const size_t node_count = m_mesh.m_instance_sizes.at(instance);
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
            if (!m_mesh.m_node_sets.emplace(key, std::move(indices)).second)
                throw std::invalid_argument("Duplicate node set " + p_name);
            return;
        }
        const auto &cell = reference_cell(p_type);
        const size_t width = cell.m_coefficients.size();
        if (indices.size() % width)
            throw std::invalid_argument("Incomplete connectivity in " + p_name);
        if (cell.m_dimension == 3)
        {
            if (!m_mesh.m_block_types.emplace(key, p_type).second)
                throw std::invalid_argument("Duplicate block " + p_name);
            m_mesh.m_block_instances.emplace(key, instance);
            m_mesh.m_cells.emplace(key, std::move(indices));
        }
        else
        {
            auto &triangles = m_mesh.m_surfaces[key];
            for (size_t start = 0; start < indices.size(); start += width)
                for (const auto &face : cell.m_faces)
                    triangles.push_back(
                        {indices[start + face[0]], indices[start + face[1]], indices[start + face[2]]});
            auto &faces = m_mesh.m_surface_cells[key][width];
            faces.insert(faces.end(), indices.begin(), indices.end());
        }
    }

    PlacedMesh MeshBuilder::finish() &&
    {
        return std::move(m_mesh);
    }
    std::string MeshBuilder::encode_layout(const PlacedMesh &p_part)
    {
        std::ostringstream output;
        size_t offset = 0;
        for (const auto &instance : p_part.m_instance_order)
        {
            const auto prefix = p_part.table_name(instance, "");
            output << "instance " << std::quoted(instance) << ' ' << p_part.m_instance_sizes.at(instance)
                   << '\n';
            const auto write = [&](const std::string &p_key, const std::string &p_type,
                                   const auto &p_indices) {
                output << "table " << std::quoted(p_key.substr(prefix.size())) << ' ' << std::quoted(p_type)
                       << ' ' << p_indices.size();
                for (int node : p_indices)
                    output << ' ' << node - offset;
                output << '\n';
            };
            for (const auto &[key, indices] : p_part.m_cells)
                if (key.starts_with(prefix))
                    write(key, p_part.block_type(key), indices);
            for (const auto &[key, indices] : p_part.m_node_sets)
                if (key.starts_with(prefix))
                    write(key, "", indices);
            for (const auto &[key, face_blocks] : p_part.m_surface_cells)
                if (key.starts_with(prefix))
                    for (const auto &[width, indices] : face_blocks)
                        write(key, surface_name(width), indices);
            offset += p_part.m_instance_sizes.at(instance);
        }
        return output.str();
    }

    PlacedMesh MeshBuilder::decode_layout(const std::string &p_layout, std::span<const Point> p_nodes)
    {
        MeshBuilder builder;
        size_t offset = 0, instance_count = 0;
        std::istringstream input(p_layout);
        for (std::string kind; input >> kind;)
        {
            std::string name, type;
            size_t count;
            if (!(input >> std::quoted(name)))
                throw std::invalid_argument("Invalid archived mesh name");
            if (kind == "instance")
            {
                if (!(input >> count) || count > p_nodes.size() - offset)
                    throw std::invalid_argument("Invalid archived instance range");
                std::vector<double> coordinates;
                coordinates.reserve(3 * count);
                for (const auto &point : p_nodes.subspan(offset, count))
                    coordinates.insert(coordinates.end(), point.begin(), point.end());
                builder.add_instance(name, coordinates);
                offset += count;
                ++instance_count;
            }
            else if (kind == "table" && instance_count)
            {
                if (!(input >> std::quoted(type) >> count) || count > p_layout.size())
                    throw std::invalid_argument("Invalid archived mesh table");
                std::vector<int32_t> indices(count);
                for (auto &index : indices)
                    if (!(input >> index))
                        throw std::invalid_argument("Invalid archived node index");
                builder.add_table(instance_count - 1, name, type, indices);
            }
            else
                throw std::invalid_argument("Unknown archived mesh record " + kind);
        }
        if (offset != p_nodes.size())
            throw std::invalid_argument("Incomplete archived mesh");
        return std::move(builder).finish();
    }
} // namespace torchfea
