#include "cad/gmsh.h"
#include "part/elements/dimension3/c3d4.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <unordered_map>

namespace torchfea::cad
{
    namespace
    {
        void generate(const double p_size, const int p_dimension)
        {
            if (!std::isfinite(p_size) || p_size <= 0.)
                throw std::invalid_argument("Expected a finite positive CAD mesh size.");
            TORCHFEA_GMSH(OptionSetNumber, "Mesh.MeshSizeMin", p_size);
            TORCHFEA_GMSH(OptionSetNumber, "Mesh.MeshSizeMax", p_size);
            TORCHFEA_GMSH(ModelMeshGenerate, p_dimension);
        }

        std::vector<int> entities(const int p_dim)
        {
            GmshArray<int> pairs;
            TORCHFEA_GMSH(ModelGetEntities, &pairs.m_data, &pairs.m_size, p_dim);
            std::vector<int> tags;
            for (size_t i = 1; i < pairs.m_size; i += 2)
                tags.push_back(pairs.m_data[i]);
            return tags;
        }

        struct Nodes
        {
            GmshArray<size_t> m_tags;
            GmshArray<double> m_coordinates;
            Nodes(const int p_dim = -1, const int p_tag = -1)
            {
                GmshArray<double> parameters;
                TORCHFEA_GMSH(ModelMeshGetNodes, &this->m_tags.m_data, &this->m_tags.m_size,
                              &this->m_coordinates.m_data, &this->m_coordinates.m_size, &parameters.m_data,
                              &parameters.m_size, p_dim, p_tag, p_dim >= 0, 0);
            }
        };

        // Gmsh tags may be sparse, nonmonotone and unrelated to element rows.
        struct LocalMesh
        {
            torch::Tensor m_nodes;
            std::unordered_map<size_t, int64_t> m_rows;
            LocalMesh()
            {
                const Nodes nodes;
                const auto count = static_cast<int64_t>(nodes.m_tags.m_size);
                TORCH_CHECK(count && nodes.m_coordinates.m_size == 3 * nodes.m_tags.m_size, "Invalid Gmsh nodes.");
                this->m_nodes = torch::from_blob(nodes.m_coordinates.m_data, {count, 3}, torch::kDouble).clone();
                this->m_rows.reserve(count);
                for (int64_t i = 0; i < count; ++i)
                    this->m_rows.emplace(nodes.m_tags.m_data[i], i);
            }

            std::vector<int64_t> elements(const int p_type, const int p_tag) const
            {
                GmshArray<size_t> elements, nodes;
                TORCHFEA_GMSH(ModelMeshGetElementsByType, p_type, &elements.m_data, &elements.m_size, &nodes.m_data,
                              &nodes.m_size, p_tag, 0, 1);
                TORCH_CHECK(nodes.m_size == elements.m_size * (p_type == 2 ? 3 : 4), "Invalid Gmsh connectivity.");
                std::vector<int64_t> result;
                result.reserve(nodes.m_size);
                for (const auto tag : nodes.values())
                    result.push_back(this->m_rows.at(tag));
                return result;
            }
        };

        std::vector<int64_t> range(const int64_t p_begin, const int64_t p_end)
        {
            std::vector<int64_t> rows(p_end - p_begin);
            std::iota(rows.begin(), rows.end(), p_begin);
            return rows;
        }

        struct FaceHash
        {
            size_t operator()(const std::array<int64_t, 3> &p_nodes) const noexcept
            {
                size_t hash = 0;
                for (const auto node : p_nodes)
                    hash ^= std::hash<int64_t>{}(node) + 0x9e3779b9u + (hash << 6) + (hash >> 2);
                return hash;
            }
        };

        struct Face
        {
            int m_tag;
            int64_t m_row = -1;
            int m_side = -1;
            int m_incidence = 0;
        };

        struct Groups
        {
            std::array<std::vector<int64_t>, 4> m_rows;
            SurfaceDefinition surface()
            {
                SurfaceDefinition result;
                for (int i = 0; i < 4; ++i)
                {
                    auto &rows = this->m_rows[i];
                    if (rows.empty())
                        continue;
                    std::sort(rows.begin(), rows.end());
                    result.m_groups.push_back({"C3D4", std::move(rows), i});
                }
                return result;
            }
        };
    }

    TriangleMesh generate_preview(const double p_size)
    {
        generate(p_size, 2);
        const LocalMesh mesh;
        std::vector<int64_t> triangles, tags;
        for (const auto tag : entities(2))
        {
            const auto rows = mesh.elements(2, tag);
            triangles.insert(triangles.end(), rows.begin(), rows.end());
            tags.insert(tags.end(), rows.size() / 3, tag);
        }
        TORCH_CHECK(!tags.empty(), "No triangles in CAD preview.");
        return {mesh.m_nodes, torch::tensor(triangles, torch::kLong).reshape({-1, 3}),
                torch::tensor(tags, torch::kLong)};
    }

    MeshData generate_volume(const double p_size, const std::string &p_exterior)
    {
        generate(p_size, 3);
        const LocalMesh mesh;
        MeshData result;
        result.m_nodes = mesh.m_nodes;
        result.m_node_sets["all"] = range(0, result.m_nodes.size(0));
        std::vector<int64_t> cells;
        for (const auto tag : entities(3))
        {
            const auto rows = mesh.elements(4, tag);
            TORCH_CHECK(!rows.empty(), "No C3D4 elements in volume ", tag);
            const auto first = cells.size() / 4;
            cells.insert(cells.end(), rows.begin(), rows.end());
            result.m_element_sets.emplace("gmsh_volume_" + std::to_string(tag), range(first, cells.size() / 4));
        }
        TORCH_CHECK(!cells.empty(), "No solid volumes in CAD mesh.");
        result.m_connectivity = torch::tensor(cells, torch::kLong).reshape({-1, 4});
        result.m_element_sets["all"] = range(0, cells.size() / 4);

        for (const auto dim : {0, 1})
        {
            for (const auto tag : entities(dim))
            {
                const Nodes nodes(dim, tag);
                auto &rows = result.m_node_sets[(dim == 0 ? "gmsh_vertex_" : "gmsh_curve_") + std::to_string(tag)];
                for (const auto node : nodes.m_tags.values())
                    rows.push_back(mesh.m_rows.at(node));
                std::sort(rows.begin(), rows.end());
                rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
            }
        }

        // Only retain meshed CAD faces. An interface between fragments has two owners.
        std::unordered_map<std::array<int64_t, 3>, Face, FaceHash> faces;
        for (const auto tag : entities(2))
        {
            auto rows = mesh.elements(2, tag);
            if (rows.empty())
                continue;
            for (size_t i = 0; i < rows.size(); i += 3)
            {
                std::array key{rows[i], rows[i + 1], rows[i + 2]};
                std::sort(key.begin(), key.end());
                TORCH_CHECK(faces.emplace(key, Face{tag}).second, "Duplicate CAD triangle on surface ", tag);
            }
            std::sort(rows.begin(), rows.end());
            rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
            result.m_node_sets.emplace("gmsh_nodes_" + std::to_string(tag), std::move(rows));
        }
        std::map<int, Groups> groups;
        for (int64_t row = 0; row < result.m_connectivity.size(0); ++row)
        {
            const auto *cell = cells.data() + 4 * row;
            for (int side = 0; side < 4; ++side)
            {
                const auto &ids = C3D4::m_surface_nodes[side];
                std::array key{cell[ids[0]], cell[ids[1]], cell[ids[2]]};
                std::sort(key.begin(), key.end());
                const auto match = faces.find(key);
                if (match == faces.end())
                    continue;
                auto &face = match->second;
                face.m_row = row;
                face.m_side = side;
                ++face.m_incidence;
                groups[face.m_tag].m_rows[side].push_back(row);
            }
        }
        Groups exterior;
        std::vector<bool> on_surface(mesh.m_nodes.size(0));
        for (const auto &[key, face] : faces)
        {
            TORCH_CHECK(face.m_incidence == 1 || face.m_incidence == 2, "Unmatched or non-manifold CAD surface ",
                        face.m_tag);
            if (face.m_incidence == 2)
                continue;
            exterior.m_rows[face.m_side].push_back(face.m_row);
            for (const auto index : key)
                on_surface[index] = true;
        }
        auto &nodes = result.m_node_sets["surface_all"];
        for (int64_t i = 0; i < mesh.m_nodes.size(0); ++i)
            if (on_surface[i])
                nodes.push_back(i);
        TORCH_CHECK(!nodes.empty(), "No exterior faces in CAD volume.");
        for (auto &[tag, group] : groups)
            result.m_surfaces.emplace("gmsh_surface_" + std::to_string(tag), group.surface());
        TORCH_CHECK(!p_exterior.empty() && p_exterior != "part_extern" &&
                        result.m_surfaces.emplace(p_exterior, exterior.surface()).second,
                    "Invalid CAD exterior name: ", p_exterior);
        return result;
    }

    PartDefinition MeshData::to_part(const uint8_t p_order) const
    {
        TORCH_CHECK(p_order == 1 || p_order == 2, "CAD mesh order must be 1 or 2.");
        PartDefinition part(PartParameters(this->m_nodes), p_order);
        TORCH_CHECK(this->m_connectivity.device().is_cpu() && this->m_connectivity.dim() == 2 &&
                        this->m_connectivity.size(1) == 4,
                    "Expected CPU C3D4 connectivity [E,4].");
        const auto connectivity = this->m_connectivity.contiguous();
        const auto cells = connectivity.accessor<int64_t, 2>();
        std::vector<std::vector<int64_t>> elements;
        elements.reserve(cells.size(0));
        for (int64_t row = 0; row < cells.size(0); ++row)
            elements.emplace_back(cells[row].data(), cells[row].data() + 4);
        part.add_element(C3D4Definition(std::move(elements)), "C3D4");
        for (const auto &[name, rows] : this->m_node_sets)
            part.add_node_set(rows, name);
        for (const auto &[name, surface] : this->m_surfaces)
            part.add_surface(surface, name);
        return part;
    }
}
