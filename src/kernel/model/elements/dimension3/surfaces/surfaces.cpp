#include "model/elements/dimension3/surfaces/surfaces.h"

#include "model/elements/dimension3/surfaces/t3.h"
#include "model/elements/dimension3/surfaces/t6.h"
#include "model/elements/dimension3/surfaces/q4.h"
#include "model/elements/dimension3/surfaces/q8.h"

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
}  // namespace torchfea
