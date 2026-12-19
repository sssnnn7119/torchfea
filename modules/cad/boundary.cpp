#include "cad/boundary.h"
#include "cad/gmsh.h"

#include <algorithm>
#include <numeric>

namespace torchfea::cad
{
    namespace
    {
        TriangleMesh checked_shell(const TriangleMesh &p_mesh)
        {
            const auto &nodes = p_mesh.m_nodes;
            const auto &triangles = p_mesh.m_triangles;
            TORCH_CHECK(nodes.defined() && nodes.is_floating_point() && nodes.dim() == 2 && nodes.size(0) >= 4 &&
                            nodes.size(1) == 3 && nodes.isfinite().all().item<bool>(),
                        "Expected finite boundary nodes [N,3].");
            TORCH_CHECK(triangles.defined() && at::isIntegralType(triangles.scalar_type(), false) &&
                            triangles.dim() == 2 && triangles.size(0) >= 4 && triangles.size(1) == 3,
                        "Expected integer boundary triangles [T,3].");
            TriangleMesh shell{nodes.detach().to(torch::kCPU, torch::kDouble, false, true).contiguous(),
                               triangles.to(torch::kCPU, torch::kLong, false, true).contiguous(),
                               {}};
            const auto faces = shell.m_triangles.accessor<int64_t, 2>();
            std::map<std::pair<int64_t, int64_t>, int> edges;
            std::vector<bool> used(nodes.size(0));
            for (int64_t i = 0; i < faces.size(0); ++i)
            {
                for (int j = 0; j < 3; ++j)
                {
                    const auto a = faces[i][j], b = faces[i][(j + 1) % 3];
                    TORCH_CHECK(a >= 0 && a < nodes.size(0) && a != b, "Invalid CAD triangle at row ", i);
                    used[a] = true;
                    ++edges[std::minmax(a, b)];
                }
            }
            TORCH_CHECK(std::ranges::all_of(used, [](const bool p_used) { return p_used; }),
                        "Boundary contains unused vertices.");
            for (const auto &[edge, count] : edges)
                TORCH_CHECK(count == 2, "Expected a closed manifold boundary at edge ", edge.first, ", ", edge.second);
            const auto vertices = shell.m_nodes.index_select(0, shell.m_triangles.flatten()).view({-1, 3, 3});
            const auto cross = torch::cross(vertices.select(1, 1) - vertices.select(1, 0),
                                            vertices.select(1, 2) - vertices.select(1, 0), 1);
            TORCH_CHECK(cross.square().sum(1).gt(0).all().item<bool>(), "Degenerate CAD boundary triangle.");
            return shell;
        }
    }

    void CADBoundary::set_exterior(TriangleMesh p_mesh, std::string p_name)
    {
        if (p_name.empty())
            p_name = "surface_0_All";
        for (const auto &[name, mesh] : this->m_cavities)
            TORCH_CHECK(name != p_name, "Duplicate boundary name: ", p_name);
        this->m_exterior = {std::move(p_name), checked_shell(p_mesh)};
    }

    std::string CADBoundary::add_cavity(TriangleMesh p_mesh, std::string p_name)
    {
        const auto exists = [&](const std::string &p_candidate)
        {
            return this->m_exterior.first == p_candidate ||
                   std::ranges::any_of(this->m_cavities,
                                       [&](const auto &p_shell) { return p_shell.first == p_candidate; });
        };
        if (p_name.empty())
        {
            size_t i = 1;
            do
            {
                p_name = "surface_" + std::to_string(i++) + "_All";
            } while (exists(p_name));
        }
        TORCH_CHECK(!exists(p_name), "Duplicate boundary name: ", p_name);
        this->m_cavities.emplace_back(p_name, checked_shell(p_mesh));
        return p_name;
    }

    MeshData CADBoundary::mesh_data(const double p_mesh_size) const
    {
        TORCH_CHECK(this->m_exterior.second.m_nodes.defined(), "Set the exterior boundary before meshing.");
        const GmshSession session;
        std::map<int, std::string> names;
        std::vector<int> loops;
        size_t offset = 1;
        const auto add_shell = [&](const std::pair<std::string, TriangleMesh> &p_shell)
        {
            const auto &[name, mesh] = p_shell;
            const int tag = TORCHFEA_GMSH(ModelAddDiscreteEntity, 2, -1, nullptr, 0);
            names.emplace(tag, name);
            std::vector<size_t> tags(mesh.m_nodes.size(0));
            std::iota(tags.begin(), tags.end(), offset);
            TORCHFEA_GMSH(ModelMeshAddNodes, 2, tag, tags.data(), tags.size(), mesh.m_nodes.data_ptr<double>(),
                          mesh.m_nodes.numel(), nullptr, 0);
            std::vector<size_t> rows(mesh.m_triangles.numel());
            const auto *connectivity = mesh.m_triangles.data_ptr<int64_t>();
            for (size_t i = 0; i < rows.size(); ++i)
                rows[i] = connectivity[i] + offset;
            TORCHFEA_GMSH(ModelMeshAddElementsByType, tag, 2, nullptr, 0, rows.data(), rows.size());
            loops.push_back(TORCHFEA_GMSH(ModelGeoAddSurfaceLoop, &tag, 1, -1));
            offset += tags.size();
        };
        add_shell(this->m_exterior);
        for (const auto &shell : this->m_cavities)
            add_shell(shell);
        TORCHFEA_GMSH(ModelGeoAddVolume, loops.data(), loops.size(), -1);
        TORCHFEA_GMSH(ModelGeoSynchronize);
        auto mesh = generate_volume(p_mesh_size, "extern");
        for (const auto &[tag, name] : names)
        {
            const auto suffix = std::to_string(tag);
            TORCH_CHECK(name != "part_extern" &&
                            mesh.m_surfaces.emplace(name, mesh.m_surfaces.at("gmsh_surface_" + suffix)).second &&
                            mesh.m_node_sets.emplace(name, mesh.m_node_sets.at("gmsh_nodes_" + suffix)).second,
                        "Reserved boundary name: ", name);
        }
        return mesh;
    }
}
