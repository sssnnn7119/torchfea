#include "assembly/constraints/couple.h"

#include "assembly/assembly.h"
#include "utils/rotation.h"

namespace torchfea
{

    std::shared_ptr<BaseConstraint> CoupleDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<CoupleDefinition>(*this);
        }
        return std::shared_ptr<Couple>(new Couple(std::move(definition)));
    }

    CoupleRuntime::CoupleRuntime(const CoupleDefinition &p_definition, const CoupleParameters &, const AssemblyRuntime &p_runtime)
    {
        const auto &def = p_definition;
        const auto &instance = p_runtime.get_instance(def.m_instance);
        const auto nodes =
            torch::tensor(instance.get_part_runtime()->m_node_sets.at(def.m_set),
                          torch::TensorOptions().dtype(torch::kLong).device(p_runtime.get_device()));
        const auto &x = instance.get_nodes();
        const auto &point = p_runtime.get_reference_point(def.m_rp);
        this->m_offsets = x.index_select(0, nodes) - point.get_node().to(x);
        this->m_nodes = p_runtime.get_rgc_slice(def.m_instance).first + nodes.unsqueeze(1) * 3 +
                          torch::arange(3, nodes.options());
        this->m_rp = p_runtime.get_rgc_slice(def.m_rp).first + torch::arange(6, nodes.options());
        this->m_device = p_runtime.get_device();
    }

    torch::Tensor CoupleRuntime::get_input_dofs() const
    {
        return this->m_rp;
    }

    torch::Tensor CoupleRuntime::get_output_dofs() const
    {
        return this->m_nodes.flatten();
    }

    void CoupleRuntime::set_required_DoFs(torch::Tensor &p_mask) const
    {
        p_mask.index_fill_(0, this->get_output_dofs(), false);
        p_mask.index_fill_(0, this->get_input_dofs(), true);
    }

    torch::Tensor CoupleRuntime::modify_RGC(const torch::Tensor &p_rgc) const
    {
        const auto q = p_rgc.index_select(0, this->m_rp);
        const auto rotation = Rotation::from_rotvec(q.slice(0, 3)).as_matrix();
        const auto displacement =
            this->m_offsets.matmul((rotation - torch::eye(3, q.options())).t()) + q.slice(0, 0, 3);
        return p_rgc.index_copy(0, this->get_output_dofs(), displacement.flatten());
    }

    void CoupleRuntime::modify_R_K(const torch::Tensor &p_rgc, torch::Tensor &p_force,
                                   torch::Tensor &p_indices, torch::Tensor &p_values) const
    {
        const auto &runtime = *this;
        const auto [rotation, first, second] =
            Rotation::matrix_derivatives(p_rgc.index_select(0, runtime.m_rp).slice(0, 3));
        const auto jac = torch::cat({torch::eye(3, p_rgc.options()).expand({runtime.m_offsets.size(0), 3, 3}),
                                     torch::einsum("abi,nb->nai", {first, runtime.m_offsets})},
                                    2)
                             .reshape({-1, 6});
        const auto slaves = this->get_output_dofs();
        const auto force = p_force.index_select(0, slaves);
        p_force = p_force.index_fill(0, slaves, 0.).index_add(0, runtime.m_rp, jac.t().matmul(force));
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
            const auto master = runtime.m_rp.expand({outside.numel() / 6, 6}).flatten();
            const auto mapped = axis == 0 ? torch::stack({master, outside}) : torch::stack({outside, master});
            const auto weight = jac.index_select(0, row.index({dependent}));
            p_indices = torch::cat({p_indices.index({torch::indexing::Slice(), ~dependent}), mapped}, 1);
            p_values = torch::cat({p_values.index({~dependent}),
                                   (p_values.index({dependent}).unsqueeze(1) * weight).flatten()});
        }
        const auto geometric =
            torch::einsum("na,abij,nb->ij", {force.reshape({-1, 3}), second, runtime.m_offsets});
        const auto rot = runtime.m_rp.slice(0, 3);
        p_indices = torch::cat({p_indices, torch::stack({rot.repeat_interleave(3), rot.repeat({3})})}, 1);
        p_values = torch::cat({p_values, geometric.flatten()});
    }

    CoupleRuntime &Couple::get_runtime(torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const CoupleRuntime &Couple::get_runtime(torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const CoupleRuntime> Couple::get_shared_runtime(torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

    void Couple::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected CoupleParameters.");
        this->set_parameters(*parameters);
    }
}  // namespace torchfea
