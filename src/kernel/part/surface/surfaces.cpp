#include "part/surface/surfaces.h"

#include <algorithm>
#include <utility>

namespace torchfea
{
    std::vector<std::shared_ptr<const BaseSurfaceDefinition>> create_surface_definitions(
        std::vector<std::vector<int64_t>> p_faces)
    {
        const auto &types = BaseSurfaceDefinition::_registry();
        std::vector<std::vector<std::vector<int64_t>>> groups(types.size());
        for (auto &face : p_faces)
        {
            const auto type = std::ranges::find(types, face.size(), &BaseSurfaceDefinition::Type::m_node_count);
            TORCH_CHECK(type != types.end(), "Unsupported surface interpolation type.");
            groups[type - types.begin()].push_back(std::move(face));
        }

        std::vector<std::shared_ptr<const BaseSurfaceDefinition>> surfaces;
        for (std::size_t index = 0; index < types.size(); ++index)
        {
            if (!groups[index].empty())
            {
                surfaces.push_back(types[index].m_create(std::move(groups[index])));
            }
        }
        return surfaces;
    }
} // namespace torchfea
