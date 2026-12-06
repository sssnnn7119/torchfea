#include "model/boundarys/boundary_condition.h"
#include "model/instance.h"
#include "utils/tensor.h"
#include <torch/library.h>

namespace torchfea
{
    void BoundaryCondition::apply(const BoundaryDefinition &p_boundary, const Instance &p_instance,
                                  FixedComponents &p_fixed) const
    {
        const auto key = p_instance.m_part->table_name(p_boundary.m_instance, p_boundary.m_node_set);
        for (int node : p_instance.require_node_set(key))
            p_fixed.m_nodes[node] |= p_boundary.m_axes;
    }

    void BoundaryCondition::validate_target(const BoundaryDefinition &p_boundary, const Instance &p_instance,
                                            size_t) const
    {
        if (!p_instance.m_part ||
            !p_instance.node_set(p_instance.m_part->table_name(p_boundary.m_instance, p_boundary.m_node_set)))
            throw std::invalid_argument("Unknown instance or node set: " + p_boundary.m_instance + "/" +
                                        p_boundary.m_node_set);
    }

    int BoundaryCondition::component_mask() const
    {
        return 7;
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
