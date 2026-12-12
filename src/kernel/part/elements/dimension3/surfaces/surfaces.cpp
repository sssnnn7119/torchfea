#include "part/elements/dimension3/surfaces/surfaces.h"

#include "part/elements/dimension3/surfaces/q4.h"
#include "part/elements/dimension3/surfaces/q8.h"
#include "part/elements/dimension3/surfaces/t3.h"
#include "part/elements/dimension3/surfaces/t6.h"

#include <algorithm>
#include <array>
#include <utility>

namespace torchfea
{
    std::vector<std::shared_ptr<const SurfaceDefinition>>
    create_surface_definitions(std::vector<std::vector<int64_t>> p_faces)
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

        std::vector<std::shared_ptr<const SurfaceDefinition>> surfaces;
        if (!groups[0].empty())
        {
            surfaces.push_back(std::make_shared<T3Definition>(std::move(groups[0])));
        }
        if (!groups[1].empty())
        {
            surfaces.push_back(std::make_shared<T6Definition>(std::move(groups[1])));
        }
        if (!groups[2].empty())
        {
            surfaces.push_back(std::make_shared<Q4Definition>(std::move(groups[2])));
        }
        if (!groups[3].empty())
        {
            surfaces.push_back(std::make_shared<Q8Definition>(std::move(groups[3])));
        }
        return surfaces;
    }
}  // namespace torchfea
