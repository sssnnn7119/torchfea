#include "model/constraints/couple.h"

#include "detail/tensor_graph.h"

#include "model/assembly.h"
#include "utils/rotation.h"

namespace torchfea
{
    using torch::indexing::None;
    using torch::indexing::Slice;

    Couple::Couple(std::string p_instance_name, std::string p_set_nodes_name, std::string p_rp_name)
        : m_instance_name(std::move(p_instance_name)), m_set_nodes_name(std::move(p_set_nodes_name)),
          m_rp_name(std::move(p_rp_name))
    {
    }
    void Couple::initialize(Assembly &p_assembly)
    {
        this->BaseConstraint::initialize(p_assembly);
        this->m_node_lookup = torch::Tensor{};
        this->m_indexNodes = std::get<0>(this->get_assembly()
                                             ->get_instance(this->m_instance_name)
                                             ->get_node_sets()
                                             .at(this->m_set_nodes_name)
                                             .sort());
        this->m_rp_index = this->get_assembly()->get_reference_point(this->m_rp_name)->m_RGC_index;
        this->m_couple_index = this->get_assembly()->get_instance(this->m_instance_name)->m_RGC_index;
        const auto instance = this->get_assembly()->get_instance(this->m_instance_name);
        this->m_instance_RGC_index = instance->m_RGC_index;
        const auto index_global = instance->get_nodes().index({this->m_indexNodes});
        this->m_ref_location = index_global - this->get_assembly()->get_reference_point(this->m_rp_name)->m_node;
    }
    torch::Tensor Couple::get_input_dofs() const
    {
        const auto start = this->get_assembly()->m_RGC_list_indexStart.at(this->m_rp_index);
        return torch::arange(start, start + 6, torch::kLong);
    }
    torch::Tensor Couple::get_output_dofs() const
    {
        const auto start = this->get_assembly()->m_RGC_list_indexStart.at(this->m_instance_RGC_index);
        return (start + this->m_indexNodes.unsqueeze(1) * 3 + torch::arange(3, torch::kLong)).reshape(-1);
    }
    std::vector<torch::Tensor> &Couple::modify_RGC(std::vector<torch::Tensor> &p_RGC) const
    {
        p_RGC.at(this->m_couple_index) = p_RGC.at(this->m_couple_index).clone();
        p_RGC.at(this->m_couple_index)
            .index_put_({this->m_indexNodes},
                        p_RGC.at(this->m_rp_index).slice(0, 0, 3) +
                            Rotation::from_rotvec(p_RGC.at(this->m_rp_index).slice(0, 3))
                                .apply(this->m_ref_location) -
                            this->m_ref_location);
        return p_RGC;
    }
    std::vector<torch::Tensor> &Couple::set_required_DoFs(
        std::vector<torch::Tensor> &p_RGC_remain_index) const
    {
        p_RGC_remain_index.at(this->m_couple_index).index_put_({this->m_indexNodes}, false);
        p_RGC_remain_index.at(this->m_rp_index).fill_(true);
        return p_RGC_remain_index;
    }
    std::vector<torch::Tensor> Couple::modify_R_K(const std::vector<torch::Tensor> &p_RGC,
                                                  const torch::Tensor &p_R0, const torch::Tensor &p_K_indices,
                                                  const torch::Tensor &p_K_values, bool p_if_onlyforce) const
    {
        if (!p_if_onlyforce && (!p_K_indices.defined() || !p_K_values.defined()))
        {
            throw std::invalid_argument("K_indices and K_values must be provided when if_onlyforce is False");
        }
        const auto &starts = this->get_assembly()->m_RGC_list_indexStart;
        const auto node_start = starts.at(this->m_instance_RGC_index);
        const auto rp_start = starts.at(this->m_rp_index);
        const auto nodes = this->m_indexNodes.to(p_R0.device(), torch::kLong);
        const auto node_dofs = node_start + nodes.unsqueeze(1) * 3 + torch::arange(3, p_R0.device());
        auto residual = torch::zeros_like(p_R0);
        if (nodes.numel() == 0)
        {
            if (p_if_onlyforce)
            {
                return {residual};
            }
            return {residual, p_K_indices.new_empty({2, 0}), p_K_values.new_empty({0})};
        }
        const auto [first, second] = this->_calculate_Ydotz(p_RGC);
        const auto nodal_force = p_R0.index({node_dofs});
        residual.slice(0, rp_start, rp_start + 6)
            .copy_(torch::cat({nodal_force.sum(0), torch::einsum("na,nai->i", {nodal_force, first})}));
        if (p_if_onlyforce)
        {
            return {residual};
        }
        const auto node_count = (starts.at(this->m_instance_RGC_index + 1) - node_start) / 3;
        auto lookup = this->m_node_lookup;
        if (!lookup.defined() || lookup.device() != p_R0.device() || lookup.numel() != node_count)
        {
            lookup = torch::full({node_count}, -1, nodes.options());
            lookup.index_put_({nodes}, torch::arange(nodes.numel(), p_R0.device()));
            this->m_node_lookup = lookup;
        }
        const auto local_dofs = p_K_indices - node_start;
        const auto local_nodes = torch::floor_divide(local_dofs, 3);
        const auto positions = lookup.index({local_nodes.clamp(0, node_count - 1)});
        const auto coupled = (local_nodes >= 0) & (local_nodes < node_count) & (positions >= 0);
        const auto components = local_dofs.remainder(3);
        const auto row_coupled = coupled[0];
        const auto col_coupled = coupled[1];
        const auto boundary = row_coupled ^ col_coupled;
        const auto internal = row_coupled & col_coupled;
        const auto map_row = row_coupled.index({boundary});
        const auto node_row =
            torch::where(map_row, positions.index({0, boundary}), positions.index({1, boundary}));
        const auto component =
            torch::where(map_row, components.index({0, boundary}), components.index({1, boundary}));
        const auto weights =
            torch::cat({p_K_values.new_ones({component.numel(), 1}), first.index({node_row, component})}, 1);
        const auto rp_targets =
            rp_start + torch::cat({component.unsqueeze(1),
                                   torch::arange(3, 6, p_K_indices.device()).expand({component.numel(), -1})},
                                  1);
        const auto outside =
            torch::where(map_row, p_K_indices.index({1, boundary}), p_K_indices.index({0, boundary}))
                .unsqueeze(1);
        const auto cross_indices =
            torch::stack({torch::where(map_row.unsqueeze(1), rp_targets, outside).reshape(-1),
                          torch::where(map_row.unsqueeze(1), outside, rp_targets).reshape(-1)});
        const auto cross_values = (p_K_values.index({boundary, None}) * weights).reshape(-1);
        const auto jacobian =
            torch::cat({torch::eye(3, first.options()).expand({nodes.numel(), -1, -1}), first}, -1);
        const auto row_jacobian =
            jacobian.index({positions.index({0, internal}), components.index({0, internal})});
        const auto col_jacobian =
            jacobian.index({positions.index({1, internal}), components.index({1, internal})});
        auto block = row_jacobian.t().matmul(p_K_values.index({internal, None}) * col_jacobian);
        const auto geometric = torch::einsum("na,naij->ij", {nodal_force, second});
        block = block + torch::constant_pad_nd(geometric, {3, 0, 3, 0});
        const auto rp_dofs = rp_start + torch::arange(6, p_K_indices.device());
        const auto block_indices = torch::stack({rp_dofs.repeat_interleave(6), rp_dofs.repeat({6})});
        return {residual, torch::cat({cross_indices, block_indices}, 1),
                torch::cat({cross_values, block.reshape(-1)})};
    }
    std::pair<torch::Tensor, torch::Tensor> Couple::_calculate_Ydotz(
        const std::vector<torch::Tensor> &p_RGC) const
    {
        const auto z = p_RGC.at(this->m_rp_index).slice(0, 3);
        const auto [_, first, second] = Rotation::matrix_derivatives(z);
        const auto offsets = this->m_ref_location.to(z);
        return {torch::einsum("abi,nb->nai", {first, offsets}).contiguous(),
                torch::einsum("abij,nb->naij", {second, offsets})};
    }
    void Couple::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->BaseConstraint::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_node_lookup);
        p_graph.detach(this->m_ref_location);
        p_graph.detach_numpy(this->m_indexNodes);
    }
} // namespace torchfea
