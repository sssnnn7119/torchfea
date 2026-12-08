#include "model/mesh_operations.h"
#include "model/elements/reference_cell.h"
#include <map>
#include <set>
namespace torchfea
{
    namespace
    {
        using Edge = std::pair<int64_t, int64_t>;
        struct QuadraticRule
        {
            int m_width;
            std::string m_type;
            std::vector<Edge> m_edges;
        };
        /// Returns the interpolation node order for one linear Abaqus solid.
        const QuadraticRule &quadratic_rule(const std::string &p_type)
        {
            static const QuadraticRule tetra{4, "C3D10", {{0, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3}, {2, 3}}};
            static const QuadraticRule wedge{
                6, "C3D15", {{0, 1}, {1, 2}, {0, 2}, {3, 4}, {4, 5}, {3, 5}, {0, 3}, {1, 4}, {2, 5}}};
            static const QuadraticRule brick{8,
                                             "C3D20",
                                             {{0, 1},
                                              {1, 2},
                                              {2, 3},
                                              {3, 0},
                                              {4, 5},
                                              {5, 6},
                                              {6, 7},
                                              {7, 4},
                                              {0, 4},
                                              {1, 5},
                                              {2, 6},
                                              {3, 7}}};
            if (p_type == "C3D4")
                return tetra;
            if (p_type == "C3D6")
                return wedge;
            if (p_type == "C3D8" || p_type == "C3D8R")
                return brick;
            TORCH_CHECK_VALUE(false, "Unsupported linear element type: ", p_type);
        }
    }
    std::tuple<Tensor, std::vector<std::string>, std::vector<Tensor>, Tensor, std::vector<Tensor>>
    quadratic_mesh(const Tensor &p_nodes, const std::vector<std::string> &p_types, at::TensorList p_cells,
                   at::TensorList p_sets)
    {
        TORCH_CHECK_VALUE(p_nodes.device().is_cpu() && p_nodes.dim() == 2 && p_nodes.size(1) == 3 &&
                              p_types.size() == p_cells.size(),
                          "Invalid quadratic mesh input");
        std::map<Edge, int64_t> midpoints;
        std::vector<Tensor> linear, quadratic, sets;
        std::vector<std::string> types;
        for (size_t i = 0; i < p_types.size(); ++i)
        {
            const auto &rule = quadratic_rule(p_types[i]);
            const auto &block = p_cells[i];
            TORCH_CHECK_VALUE(block.device().is_cpu() && at::isIntegralType(block.scalar_type(), false) &&
                                  block.dim() == 2 && block.size(1) == rule.m_width,
                              "Invalid connectivity for ", p_types[i]);
            auto &cells = linear.emplace_back(block.to(at::kLong).contiguous());
            const auto r = cells.accessor<int64_t, 2>();
            for (int64_t j = 0; j < cells.size(0); ++j)
                for (const auto &[a, b] : rule.m_edges)
                {
                    auto [lo, hi] = std::minmax(r[j][a], r[j][b]);
                    TORCH_CHECK_INDEX(lo >= 0 && hi < p_nodes.size(0), "Node index outside mesh");
                    midpoints.emplace(Edge{lo, hi}, 0);
                }
            types.push_back(rule.m_type);
        }
        auto edges = at::empty({static_cast<int64_t>(midpoints.size()), 2}, at::kLong);
        auto directed = at::empty({2 * edges.size(0), 3}, at::kLong);
        auto e = edges.accessor<int64_t, 2>();
        auto d = directed.accessor<int64_t, 2>();
        int64_t i = 0;
        for (auto &[edge, index] : midpoints)
        {
            index = p_nodes.size(0) + i;
            e[i][0] = d[2 * i][0] = d[2 * i + 1][1] = edge.first;
            e[i][1] = d[2 * i][1] = d[2 * i + 1][0] = edge.second;
            d[2 * i][2] = d[2 * i + 1][2] = index;
            ++i;
        }
        const auto mids = p_nodes.index_select(0, edges.reshape({-1})).reshape({edges.size(0), 2, 3}).mean(1);
        for (size_t i = 0; i < linear.size(); ++i)
        {
            const auto &rule = quadratic_rule(p_types[i]);
            const auto &block = linear[i];
            const auto r = block.accessor<int64_t, 2>();
            auto indices = at::empty({block.size(0), static_cast<int64_t>(rule.m_edges.size())}, at::kLong);
            auto output = indices.accessor<int64_t, 2>();
            for (int64_t j = 0; j < block.size(0); ++j)
                for (size_t k = 0; k < rule.m_edges.size(); ++k)
                {
                    const auto [a, b] = rule.m_edges[k];
                    output[j][k] = midpoints.at(std::minmax(r[j][a], r[j][b]));
                }
            quadratic.push_back(at::cat({block, indices}, 1));
        }
        for (const auto &set : p_sets)
        {
            auto t = set.to(at::kCPU, at::kLong).contiguous().reshape({-1});
            std::set<int64_t> ids;
            for (int64_t n = 0; n < t.numel(); ++n)
                ids.insert(t.const_data_ptr<int64_t>()[n]);
            for (const auto &[edge, index] : midpoints)
                if (ids.contains(edge.first) && ids.contains(edge.second))
                    ids.insert(index);
            sets.push_back(at::tensor(std::vector<int64_t>(ids.begin(), ids.end()), at::kLong));
        }
        return {at::cat({p_nodes, mids}), std::move(types), std::move(quadratic), directed, std::move(sets)};
    }

    std::vector<Tensor> exterior_faces(const Tensor &p_cells, const std::string &p_type)
    {
        const auto &cell = reference_cell(p_type);
        TORCH_CHECK_VALUE(p_cells.device().is_cpu() && p_cells.dim() == 2 &&
                              p_cells.size(1) == static_cast<int64_t>(cell.m_coefficients.size()),
                          "Invalid cell connectivity");
        const auto cells = p_cells.to(at::kLong).contiguous();
        const auto rows = cells.accessor<int64_t, 2>();
        struct Face
        {
            int64_t m_row;
            size_t m_side;
            bool m_shared;
        };
        std::map<std::vector<int64_t>, Face> faces;
        for (int64_t row = 0; row < cells.size(0); ++row)
            for (size_t side = 0; side < cell.m_faces.size(); ++side)
            {
                std::vector<int64_t> nodes;
                for (int vertex : cell.m_faces[side])
                    nodes.push_back(rows[row][vertex]);
                std::sort(nodes.begin(), nodes.end());
                auto [it, inserted] = faces.try_emplace(std::move(nodes), Face{row, side, false});
                if (!inserted)
                    it->second.m_shared = true;
            }
        std::vector<std::vector<int64_t>> exterior(cell.m_faces.size());
        for (const auto &[nodes, face] : faces)
            if (!face.m_shared)
                exterior[face.m_side].push_back(face.m_row);
        std::vector<Tensor> result;
        for (auto &side : exterior)
        {
            std::sort(side.begin(), side.end());
            result.push_back(at::tensor(side, at::kLong));
        }
        return result;
    }

    Tensor select_faces(const Tensor &p_cells, const Tensor &p_labels, const Tensor &p_selection,
                        const std::string &p_type, int64_t p_side)
    {
        const auto rows = at::nonzero(at::isin(p_labels, p_selection.to(p_labels))).flatten();
        if (!rows.numel())
            return p_cells.new_empty({0, 0});
        const auto &faces = reference_cell(p_type).m_faces;
        TORCH_CHECK_VALUE(p_side >= 0 && static_cast<size_t>(p_side) < faces.size(), "Invalid surface index ",
                          p_side);
        const auto side = at::tensor(faces[p_side], p_cells.options().dtype(at::kLong));
        return p_cells.index_select(0, rows).index_select(1, side);
    }

    std::vector<Tensor> merge_surface_cells(at::TensorList p_cells)
    {
        std::map<int64_t, std::vector<Tensor>> blocks;
        for (const auto &cell : p_cells)
        {
            TORCH_CHECK_VALUE(cell.dim() == 2, "Invalid surface connectivity");
            const auto width = cell.size(1);
            TORCH_CHECK_VALUE(width == 3 || width == 6 || width == 4 || width == 8,
                              "Unsupported surface width: ", width);
            if (cell.size(0))
                blocks[width].push_back(cell);
        }
        std::vector<Tensor> result;
        for (int width : {3, 6, 4, 8})
            if (blocks.contains(width))
                result.push_back(at::cat(blocks.at(width)));
        return result;
    }
}
