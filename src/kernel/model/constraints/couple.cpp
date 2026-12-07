#include "model/constraints/couple.h"
#include "model/assembly.h"
#include "utils/rotation.h"
#include <stdexcept>
#include <utility>

namespace torchfea
{
    Couple::Couple(std::string p_instance, std::string p_node_set, int p_reference_point, std::string p_name)
        : instance_name(std::move(p_instance)), set_nodes_name(std::move(p_node_set)),
          m_reference_point(p_reference_point), m_name(std::move(p_name)) {}

    void Couple::assign_owners(const Assembly &p_assembly, size_t p_reference_count,
                               std::span<int> p_owners) const
    {
        if (m_reference_point < 0 || static_cast<size_t>(m_reference_point) >= p_reference_count)
            throw std::invalid_argument("Invalid coupling target");
        for (int node_index : p_assembly.require_node_set(instance_name, set_nodes_name))
        {
            if (p_owners[node_index] >= 0)
                throw std::invalid_argument("Overlapping boundary/coupling");
            p_owners[node_index] = m_reference_point;
        }
    }

    Couple::Couple(std::string instance_name, std::string set_nodes_name, std::string rp_name)
        : instance_name(std::move(instance_name)), set_nodes_name(std::move(set_nodes_name)),
          rp_name(std::move(rp_name))
    {
    }

    void Couple::initialize(const Assembly &assembly)
    {
        if (m_reference_point >= 0)
        {
            _instance_RGC_index = assembly.instance_RGC_index(instance_name);
            _rp_index = assembly.reference_point_RGC_index(m_reference_point);
            const auto &node_set = assembly.require_node_set(instance_name, set_nodes_name);
            const auto nodes = std::get<0>(at::tensor(node_set, at::kLong).sort());
            _indexNodes = nodes - assembly.index_start(_instance_RGC_index) / 3;
            _ref_location = assembly.placed_nodes().index_select(0, nodes) -
                            assembly.reference_points()[m_reference_point].node;
        }
        else
        {
            BaseObj::initialize(assembly);
            const auto instance = assembly.get_instances()->get(instance_name);
            const auto point = assembly.get_reference_points()->get(rp_name);
            const auto part = assembly.get_parts()->get(instance->get_field(&InstanceMembers::m_part_name).value());
            _indexNodes = std::get<0>(part->index_set(&MeshSetsMembers::m_set_nodes, set_nodes_name).sort());
            _instance_RGC_index = instance->get_object_field(ObjectMembers::_RGC_index).value();
            _rp_index = point->get_object_field(ObjectMembers::_RGC_index).value();
            const auto nodes = placed_nodes(part->get_field(&PartMembers::m_nodes).value(),
                                            instance->get_field(&InstanceMembers::m_rotation),
                                            instance->get_field(&InstanceMembers::m_translation));
            _ref_location = nodes.index_select(0, _indexNodes.to(at::kLong)) -
                            point->get_field(&ReferencePointMembers::m_node).value();
        }
        _couple_index = _instance_RGC_index;
        const auto offsets = assembly.offsets();
        m_node_start = offsets.at(_instance_RGC_index);
        m_rp_start = offsets.at(_rp_index);
        m_node_count = (offsets.at(_instance_RGC_index + 1) - m_node_start) / 3;
    }

    Tensor Couple::get_input_dofs() const
    {
        return at::arange(m_rp_start, m_rp_start + 6, at::kLong);
    }

    Tensor Couple::get_output_dofs() const
    {
        const auto nodes = _indexNodes.to(at::kLong);
        return (m_node_start + 3 * nodes.unsqueeze(-1) + at::arange(3, nodes.options())).flatten();
    }

    std::vector<Tensor> Couple::modify_RGC(std::vector<Tensor> RGC) const
    {
        auto &nodes = RGC.at(_couple_index);
        const auto &reference = RGC.at(_rp_index);
        const auto matrix = rotation(reference.slice(0, 3));
        const auto offsets = _ref_location.to(matrix);
        const auto values = reference.slice(0, 0, 3) + offsets.matmul(matrix.t()) - offsets;
        nodes = nodes.index_put({_indexNodes.to(nodes.options().dtype(at::kLong))}, values);
        return RGC;
    }

    std::vector<Tensor> Couple::set_required_DoFs(std::vector<Tensor> RGC_remain_index) const
    {
        auto &nodes = RGC_remain_index.at(_couple_index);
        nodes.index_put_({_indexNodes.to(nodes.options().dtype(at::kLong))}, false);
        RGC_remain_index.at(_rp_index).fill_(true);
        return RGC_remain_index;
    }

    std::tuple<Tensor, Tensor> Couple::_calculate_Ydotz(at::TensorList RGC) const
    {
        const auto z = RGC.at(_rp_index).slice(0, 3);
        const auto [matrix, first, second] = Rotation::matrix_derivatives(z);
        const auto offsets = _ref_location.to(z);
        return {at::einsum("abi,nb->nai", {first, offsets}).contiguous(),
                at::einsum("abij,nb->naij", {second, offsets})};
    }

    std::tuple<Tensor, Tensor, Tensor> Couple::modify_R_K(at::TensorList RGC, const Tensor &R0,
                                                        const std::optional<Tensor> &K_indices,
                                                        const std::optional<Tensor> &K_values, bool if_onlyforce) const
    {
        TORCH_CHECK_VALUE(if_onlyforce || (K_indices && K_values),
                          "K_indices and K_values must be provided when if_onlyforce is False");
        const auto [first, second] = _calculate_Ydotz(RGC);
        const auto coupled_nodes = _indexNodes.to(R0.options().dtype(at::kLong));
        using namespace at::indexing;
        auto force = at::zeros_like(R0);
        const int64_t n = coupled_nodes.numel();
        if (!n)
        {
            if (if_onlyforce)
                return {force, Tensor{}, Tensor{}};
            return std::make_tuple(force, coupled_nodes.new_empty({2, 0}), R0.new_empty({0}));
        }
        const auto axes = at::arange(3, coupled_nodes.options());
        const auto dofs = m_node_start + 3 * coupled_nodes.unsqueeze(1) + axes;
        const auto nodal = R0.index({dofs});
        const auto reaction = at::cat({nodal.sum(0), at::einsum("na,nai->i", {nodal, first})});
        force.narrow(0, m_rp_start, 6).copy_(reaction);
        if (if_onlyforce)
            return {force, Tensor{}, Tensor{}};
        const auto lookup = at::full({m_node_count}, -1, coupled_nodes.options())
                                .index_copy(0, coupled_nodes, at::arange(n, coupled_nodes.options()));
        const auto local = *K_indices - m_node_start;
        const auto nodes = at::floor_divide(local, 3);
        const auto pos = lookup.index({nodes.clamp(0, m_node_count - 1)});
        const auto coupled = (nodes >= 0) & (nodes < m_node_count) & (pos >= 0);
        const auto components = local.remainder(3);
        const auto boundary = coupled[0] ^ coupled[1], internal = coupled[0] & coupled[1];
        const auto row = coupled[0].index({boundary});
        const auto index = at::where(row, pos[0].index({boundary}), pos[1].index({boundary}));
        const auto axis = at::where(row, components[0].index({boundary}), components[1].index({boundary}));
        const auto coeff = at::cat({K_values->new_ones({axis.numel(), 1}), first.index({index, axis})}, 1);
        const auto rp = m_rp_start + at::cat({axis.unsqueeze(1), (3 + axes).expand({axis.numel(), 3})}, 1);
        const auto outside =
            at::where(row, (*K_indices)[1].index({boundary}), (*K_indices)[0].index({boundary})).unsqueeze(1);
        const auto cross = at::stack({at::where(row.unsqueeze(1), rp, outside).flatten(),
                                      at::where(row.unsqueeze(1), outside, rp).flatten()});
        const auto jac = at::cat({at::eye(3, first.options()).expand({n, 3, 3}), first}, -1);
        const auto left = jac.index({pos[0].index({internal}), components[0].index({internal})});
        const auto right = jac.index({pos[1].index({internal}), components[1].index({internal})});
        const auto block = left.t().matmul(K_values->index({internal}).unsqueeze(1) * right) +
                           at::constant_pad_nd(at::einsum("na,naij->ij", {nodal, second}), {3, 0, 3, 0}, 0);
        const auto six = m_rp_start + at::arange(6, coupled_nodes.options());
        const auto indices = at::stack({six.repeat_interleave(6), six.repeat({6})});
        return std::make_tuple(
            force, at::cat({cross, indices}, 1),
            at::cat({(coeff * K_values->index({boundary}).unsqueeze(1)).flatten(), block.flatten()}));
    }
} // namespace torchfea
