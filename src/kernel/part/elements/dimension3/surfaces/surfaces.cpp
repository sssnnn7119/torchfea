#include "part/elements/dimension3/surfaces/surfaces.h"

#include "part/elements/dimension3/surfaces/t3.h"
#include "part/elements/dimension3/surfaces/t6.h"
#include "part/elements/dimension3/surfaces/q4.h"
#include "part/elements/dimension3/surfaces/q8.h"

#include <algorithm>
#include <array>
#include <utility>

namespace torchfea
{
    std::shared_ptr<BaseSurface> create_surface(std::vector<std::vector<int64_t>> p_elems)
    {
        TORCH_CHECK(!p_elems.empty(), "Surface interpolation requires at least one face.");
        const auto node_count = p_elems.front().size();
        if (node_count == T3::m_num_nodes_per_elem)
        {
            return std::make_shared<T3>(SurfaceDefinition(std::move(p_elems)));
        }
        if (node_count == T6::m_num_nodes_per_elem)
        {
            return std::make_shared<T6>(SurfaceDefinition(std::move(p_elems)));
        }
        if (node_count == Q4::m_num_nodes_per_elem)
        {
            return std::make_shared<Q4>(SurfaceDefinition(std::move(p_elems)));
        }
        TORCH_CHECK(node_count == Q8::m_num_nodes_per_elem, "Unsupported surface interpolation type.");
        return std::make_shared<Q8>(SurfaceDefinition(std::move(p_elems)));
    }

    std::vector<std::shared_ptr<const SurfaceRuntime>>
    create_surface_runtimes(std::vector<std::vector<int64_t>> p_faces, const torch::Tensor &p_nodes)
    {
        static constexpr std::array<std::size_t, 4> node_counts{
            T3::m_num_nodes_per_elem, T6::m_num_nodes_per_elem, Q4::m_num_nodes_per_elem, Q8::m_num_nodes_per_elem};
        std::array<std::vector<std::vector<int64_t>>, node_counts.size()> groups;
        for (auto &face : p_faces)
        {
            const auto family = std::find(node_counts.begin(), node_counts.end(), face.size());
            TORCH_CHECK(family != node_counts.end(), "Unsupported surface interpolation type.");
            groups[family - node_counts.begin()].push_back(std::move(face));
        }

        std::vector<std::shared_ptr<const SurfaceRuntime>> runtimes;
        for (auto &group : groups)
        {
            if (!group.empty())
            {
                const auto surface = create_surface(std::move(group));
                runtimes.push_back(std::make_shared<SurfaceRuntime>(surface->get_definition(), surface->quadrature(), p_nodes));
            }
        }
        return runtimes;
    }
}  // namespace torchfea
