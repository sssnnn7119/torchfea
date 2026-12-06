#include "model/boundarys/boundary_condition.h"
#include "model/instance.h"
#include "utils/tensor.h"
#include <torch/library.h>

namespace torchfea
{
    std::vector<int> fixed_components(const Instance &p_instance,
                                      const std::vector<BoundaryCondition> &p_boundaries)
    {
        std::vector<int> fixed(p_instance.m_part->m_nodes.size());
        for (const auto &bc : p_boundaries)
            if (bc.m_reference < 0)
                for (int node : p_instance.require_node_set(p_instance.m_part->table_name(bc.m_instance, bc.m_node_set)))
                    fixed[node] |= bc.m_axes;
        return fixed;
    }

        /// Projects the selected Cartesian node or reference-point components onto zero displacement.
        Tensor project_components(const Tensor &p_field, const std::optional<Tensor> &p_nodes,
                                  at::IntArrayRef p_axes)
        {
            if (p_axes.empty())
                return p_field;
            const auto axes = at::tensor(p_axes, p_field.options().dtype(at::kLong));
            auto result = p_field.clone();
            if (p_nodes)
                result.index_put_({p_nodes->to(axes).flatten().unsqueeze(1), axes}, 0);
            else
                result.index_put_({axes}, 0);
            return result;
        }

        /// Updates an existing CPU DoF mask, including writable NumPy views supplied by a caller.
        void mark_components(Tensor p_mask, const std::optional<Tensor> &p_rows,
                             const std::optional<std::vector<int64_t>> &p_axes, bool p_enabled)
        {
            const auto options = p_mask.options().dtype(at::kLong);
            if (p_rows && p_axes)
                p_mask.index_put_({p_rows->to(options).flatten().unsqueeze(1), at::tensor(*p_axes, options)}, p_enabled);
            else if (p_rows)
                p_mask.index_put_({p_rows->to(options).flatten()}, p_enabled);
            else if (p_axes)
                p_mask.index_put_({at::tensor(*p_axes, options)}, p_enabled);
            else
                p_mask.fill_(p_enabled);
        }
    TORCH_LIBRARY_FRAGMENT(torchfea, m)
    {
        m.def("mark_components(Tensor(a!) mask, Tensor? rows, int[]? axes, bool enabled) -> ()", &mark_components);
    }
} // namespace torchfea
