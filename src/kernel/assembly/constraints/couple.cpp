#include "assembly/constraints/couple.h"

#include "assembly/assembly.h"
#include "utils/rotation.h"
#include "serialization/archive.h"

namespace torchfea
{

    void CoupleDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.text(this->m_instance_name);
        p_out.text(this->m_node_set_name);
        p_out.text(this->m_rp_name);
    }

    std::shared_ptr<const ConstraintDefinition> CoupleDefinition::deserialize(archive::Reader &p_in)
    {
        const auto instance_name = p_in.text();
        const auto node_set_name = p_in.text();
        const auto rp_name = p_in.text();
        return std::make_shared<CoupleDefinition>(instance_name, node_set_name, rp_name);
    }

    std::shared_ptr<BaseConstraint> CoupleDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<CoupleDefinition>(*this);
        }
        return std::shared_ptr<Couple>(new Couple(std::move(definition)));
    }

    CoupleRuntime::CoupleRuntime(const torch::Device p_device,
                                 std::shared_ptr<const CoupleDefinition> p_definition)
        : m_constraint_def(std::move(p_definition))
    {
        TORCH_CHECK(this->m_constraint_def, "Missing coupling definition.");
        this->m_device = p_device;
    }

    void CoupleRuntime::build_dofs()
    {
        const auto assembly = this->get_assembly_runtime();
        const auto &def = *this->m_constraint_def;
        const auto &instance = assembly->get_instance(def.m_instance_name);
        const auto part = instance.get_part_runtime();
        const auto &set = part->m_node_sets.at(def.m_node_set_name);
        const auto [start, end] = instance.get_rgc_slice();
        for (const auto node : set)
        {
            TORCH_CHECK(node >= 0 && node < (end - start) / 3, "Invalid coupled node.");
        }
        const auto nodes = torch::tensor(set, torch::kLong);
        this->m_output_dofs = (start + 3 * nodes.unsqueeze(1) + torch::arange(3, torch::kLong)).flatten();
        const auto [first, last] = assembly->get_reference_point(def.m_rp_name).get_rgc_slice();
        this->m_input_dofs = torch::arange(first, last, torch::kLong);
    }

    void CoupleRuntime::initialize()
    {
        const auto assembly = this->get_assembly_runtime();
        const auto &def = *this->m_constraint_def;
        const auto &instance = assembly->get_instance(def.m_instance_name);
        this->m_node_indices = this->m_output_dofs.to(this->m_device).reshape({-1, 3});
        this->m_rp_indices = this->m_input_dofs.to(this->m_device);
        const auto nodes = torch::floor_divide(this->m_node_indices.select(1, 0) - instance.get_rgc_slice().first, 3);
        const auto x = instance.get_nodes();
        this->m_offsets = x.index_select(0, nodes) - assembly->get_reference_point(def.m_rp_name).get_node().to(x);
    }

    void CoupleRuntime::modify_RGC(torch::Tensor &p_rgc) const
    {
        const auto q = p_rgc.index_select(0, this->m_rp_indices);
        const auto rotation = Rotation::from_rotvec(q.slice(0, 3)).as_matrix();
        const auto displacement =
            this->m_offsets.matmul((rotation - torch::eye(3, q.options())).t()) + q.slice(0, 0, 3);
        p_rgc.index_copy_(0, this->m_node_indices.flatten(), displacement.flatten());
    }

    void CoupleRuntime::modify_R_K(const torch::Tensor &p_rgc, torch::Tensor &p_force,
                                   torch::Tensor &p_indices, torch::Tensor &p_values) const
    {
        const auto [rotation, first, second] =
            Rotation::matrix_derivatives(p_rgc.index_select(0, this->m_rp_indices).slice(0, 3));
        const auto jac = torch::cat({torch::eye(3, p_rgc.options()).expand({this->m_offsets.size(0), 3, 3}),
                                     torch::einsum("abi,nb->nai", {first, this->m_offsets})},
                                    2)
                             .reshape({-1, 6});
        const auto slaves = this->m_node_indices.flatten();
        const auto force = p_force.index_select(0, slaves);
        p_force = p_force.index_fill(0, slaves, 0.).index_add(0, this->m_rp_indices, jac.t().matmul(force));
        if (!p_indices.defined())
        {
            return;
        }
        const auto lookup = torch::full({p_rgc.numel()}, -1, slaves.options())
                                .index_copy(0, slaves, torch::arange(slaves.numel(), slaves.options()));
        for (int axis = 0; axis < 2; ++axis)
        {
            const auto row = lookup.index_select(0, p_indices[axis]);
            const auto dependent = row >= 0;
            const auto outside =
                p_indices[1 - axis].index({dependent}).unsqueeze(1).expand({-1, 6}).flatten();
            const auto master = this->m_rp_indices.expand({outside.numel() / 6, 6}).flatten();
            const auto mapped = axis == 0 ? torch::stack({master, outside}) : torch::stack({outside, master});
            const auto weight = jac.index_select(0, row.index({dependent}));
            p_indices = torch::cat({p_indices.index({torch::indexing::Slice(), ~dependent}), mapped}, 1);
            p_values = torch::cat({p_values.index({~dependent}),
                                   (p_values.index({dependent}).unsqueeze(1) * weight).flatten()});
        }
        const auto geometric =
            torch::einsum("na,abij,nb->ij", {force.reshape({-1, 3}), second, this->m_offsets});
        const auto rot = this->m_rp_indices.slice(0, 3);
        p_indices = torch::cat({p_indices, torch::stack({rot.repeat_interleave(3), rot.repeat({3})})}, 1);
        p_values = torch::cat({p_values, geometric.flatten()});
    }

    void Couple::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected CoupleParameters.");
        this->m_parameters = parameters->clone();
    }

    CoupleRuntime &Couple::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const CoupleRuntime &Couple::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const CoupleRuntime> Couple::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
}  // namespace torchfea
