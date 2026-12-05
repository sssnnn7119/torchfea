#include "utils/tensor.h"
#include <torch/library.h>
namespace torchfea
{
    /// Adds one rigid coupling's reference-point residual, cross terms and 6x6 tangent to a COO assembly.
    ///
    /// @param[in] p_nodes Indices of the coupled nodes within the instance.
    /// @param[in] p_first First derivative of the coupling kinematics.
    /// @param[in] p_second Second derivative of the coupling kinematics.
    /// @param[in] p_residual Assembled residual in the current coordinate basis.
    /// @param[in] p_node_start First nodal degree of freedom of the instance.
    /// @param[in] p_rp_start First degree of freedom of the reference point.
    /// @param[in] p_node_count Number of mesh nodes in the indexed region.
    /// @param[in] p_indices Zero-based indices into the corresponding data.
    /// @param[in] p_values Values corresponding to the entries in index order.
    /// @return Residual and COO tangent contributions from this coupling.
    static std::tuple<Tensor, Tensor, Tensor> reduce_couple(const Tensor &p_nodes, const Tensor &p_first,
                                                     const Tensor &p_second, const Tensor &p_residual,
                                                     int64_t p_node_start, int64_t p_rp_start,
                                                     int64_t p_node_count,
                                                     const std::optional<Tensor> &p_indices,
                                                     const std::optional<Tensor> &p_values)
    {
        using namespace at::indexing;
        auto force = at::zeros_like(p_residual);
        auto empty_indices = p_nodes.new_empty({2, 0}), empty_values = p_residual.new_empty({0});
        const int64_t n = p_nodes.numel();
        if (!n)
            return {force, empty_indices, empty_values};
        const auto axes = at::arange(3, p_nodes.options());
        const auto dofs = p_node_start + 3 * p_nodes.unsqueeze(1) + axes;
        const auto nodal = p_residual.index({dofs});
        const auto reaction = at::cat({nodal.sum(0), at::einsum("na,nai->i", {nodal, p_first})});
        force.narrow(0, p_rp_start, 6).copy_(reaction);
        if (!p_indices || !p_values)
            return {force, empty_indices, empty_values};
        const auto lookup = at::full({p_node_count}, -1, p_nodes.options())
                                .index_copy(0, p_nodes, at::arange(n, p_nodes.options()));
        const auto local = *p_indices - p_node_start;
        const auto nodes = at::floor_divide(local, 3);
        const auto pos = lookup.index({nodes.clamp(0, p_node_count - 1)});
        const auto coupled = (nodes >= 0) & (nodes < p_node_count) & (pos >= 0);
        const auto components = local.remainder(3);
        const auto boundary = coupled[0] ^ coupled[1], internal = coupled[0] & coupled[1];
        const auto row = coupled[0].index({boundary});
        const auto index = at::where(row, pos[0].index({boundary}), pos[1].index({boundary}));
        const auto axis = at::where(row, components[0].index({boundary}), components[1].index({boundary}));
        const auto coeff = at::cat({p_values->new_ones({axis.numel(), 1}), p_first.index({index, axis})}, 1);
        const auto rp = p_rp_start + at::cat({axis.unsqueeze(1), (3 + axes).expand({axis.numel(), 3})}, 1);
        const auto outside =
            at::where(row, (*p_indices)[1].index({boundary}), (*p_indices)[0].index({boundary})).unsqueeze(1);
        const auto cross = at::stack({at::where(row.unsqueeze(1), rp, outside).flatten(),
                                      at::where(row.unsqueeze(1), outside, rp).flatten()});
        const auto jac = at::cat({at::eye(3, p_first.options()).expand({n, 3, 3}), p_first}, -1);
        const auto left = jac.index({pos[0].index({internal}), components[0].index({internal})});
        const auto right = jac.index({pos[1].index({internal}), components[1].index({internal})});
        const auto block = left.t().matmul(p_values->index({internal}).unsqueeze(1) * right) +
                           at::constant_pad_nd(at::einsum("na,naij->ij", {nodal, p_second}), {3, 0, 3, 0}, 0);
        const auto six = p_rp_start + at::arange(6, p_nodes.options());
        const auto indices = at::stack({six.repeat_interleave(6), six.repeat({6})});
        return {force, at::cat({cross, indices}, 1),
                at::cat({(coeff * p_values->index({boundary}).unsqueeze(1)).flatten(), block.flatten()})};
    }
    TORCH_LIBRARY_FRAGMENT(torchfea, m)
    {
        m.def("reduce_couple",
              torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(reduce_couple)));
    }
} // namespace torchfea
