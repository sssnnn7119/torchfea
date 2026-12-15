#include "assembly/constraints/couple.h"

#include "assembly/assembly.h"
#include "utils/rotation.h"
#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        const bool registered =
            ConstraintDefinition::register_type<CoupleDefinition>(); ///< Registers the Couple definition.
    } // namespace

    void CoupleDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.text(this->m_instance_name);
        p_out.text(this->m_node_set_name);
        p_out.text(this->m_rp_name);
    }

    std::shared_ptr<const ConstraintDefinition> CoupleDefinition::read_fields(archive::Reader &p_in)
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

    void Couple::build_dofs()
    {
        const auto assembly = this->get_parent().lock();
        TORCH_CHECK(assembly, "Component has no assembly.");
        const auto &def = this->get_definition();
        const auto &instance = assembly->get_instance(def.m_instance_name);
        const auto &set = instance.get_part().get_node_set(def.m_node_set_name);
        const auto [start, end] = instance.get_rgc_slice();
        this->m_output_dofs.clear();
        this->m_output_dofs.reserve(3 * set.size());
        for (const auto node : set)
        {
            TORCH_CHECK(node >= 0 && node < (end - start) / 3, "Invalid coupled node.");
            const auto first = start + 3 * node;
            this->m_output_dofs.insert(this->m_output_dofs.end(), {first, first + 1, first + 2});
        }
        const auto [first, last] = assembly->get_reference_point(def.m_rp_name).get_rgc_slice();
        this->m_input_dofs.clear();
        for (auto index = first; index < last; ++index)
        {
            this->m_input_dofs.push_back(index);
        }
    }

    torch::Tensor Couple::get_offsets() const
    {
        return this->m_offsets.defined() ? this->m_offsets.clone() : this->_compute_offsets();
    }

    torch::Tensor Couple::_compute_offsets() const
    {
        const auto assembly = this->get_parent().lock();
        TORCH_CHECK(assembly, "Coupling has no assembly.");
        const auto &def = this->get_definition();
        const auto &instance = assembly->get_instance(def.m_instance_name);
        const auto nodes = torch::tensor(instance.get_part().get_node_set(def.m_node_set_name), torch::kLong);
        return instance.get_nodes(nodes) - assembly->get_reference_point(def.m_rp_name).get_node();
    }

    void Couple::prepare()
    {
        BaseConstraint::prepare();
        this->m_offsets = this->_compute_offsets();
    }

    void Couple::modify_RGC(torch::Tensor &p_rgc) const
    {
        const auto input =
            this->m_input_indices.defined() ? this->m_input_indices : torch::tensor(this->m_input_dofs, torch::kLong);
        const auto output = this->m_output_indices.defined() ? this->m_output_indices
                                                             : torch::tensor(this->m_output_dofs, torch::kLong);
        const auto offsets = this->m_offsets.defined() ? this->m_offsets : this->_compute_offsets();
        const auto q = p_rgc.index_select(0, input);
        const auto rotation = Rotation::from_rotvec(q.slice(0, 3)).as_matrix();
        const auto displacement = offsets.matmul((rotation - torch::eye(3, q.options())).t()) + q.slice(0, 0, 3);
        p_rgc.index_copy_(0, output, displacement.flatten());
    }

    void Couple::modify_R_K(const torch::Tensor &p_rgc, torch::Tensor &p_force, torch::Tensor &p_indices,
                            torch::Tensor &p_values) const
    {
        const auto [rotation, first, second] =
            Rotation::matrix_derivatives(p_rgc.index_select(0, this->m_input_indices).slice(0, 3));
        const auto jac = torch::cat({torch::eye(3, p_rgc.options()).expand({this->m_offsets.size(0), 3, 3}),
                                     torch::einsum("abi,nb->nai", {first, this->m_offsets})},
                                    2)
                             .reshape({-1, 6});
        const auto &slaves = this->m_output_indices;
        const auto force = p_force.index_select(0, slaves);
        p_force = p_force.index_fill(0, slaves, 0.).index_add(0, this->m_input_indices, jac.t().matmul(force));
        if (!p_indices.defined())
        {
            return;
        }
        const auto lookup = torch::full({p_rgc.numel()}, -1, slaves.options())
                                .index_copy_(0, slaves, torch::arange(slaves.numel(), slaves.options()));
        for (int axis = 0; axis < 2; ++axis)
        {
            const auto row = lookup.index_select(0, p_indices[axis]);
            const auto dependent = row >= 0;
            const auto independent = ~dependent;
            const auto outside = p_indices[1 - axis].index({dependent}).unsqueeze(1).expand({-1, 6}).flatten();
            const auto master = this->m_input_indices.expand({outside.numel() / 6, 6}).flatten();
            const auto mapped = axis == 0 ? torch::stack({master, outside}) : torch::stack({outside, master});
            const auto weight = jac.index_select(0, row.index({dependent}));
            p_indices = torch::cat({p_indices.index({torch::indexing::Slice(), independent}), mapped}, 1);
            p_values = torch::cat(
                {p_values.index({independent}), (p_values.index({dependent}).unsqueeze(1) * weight).flatten()});
        }
        const auto geometric = torch::einsum("na,abij,nb->ij", {force.reshape({-1, 3}), second, this->m_offsets});
        const auto rot = this->m_input_indices.slice(0, 3);
        p_indices = torch::cat({p_indices, ForceAndTangent::dense_coo_indices(rot)}, 1);
        p_values = torch::cat({p_values, geometric.flatten()});
    }

    void Couple::set_parameters(const ComponentParameters &p_parameters)
    {
        TORCH_CHECK(dynamic_cast<const Parameters *>(&p_parameters), "Expected CoupleParameters.");
    }

    std::shared_ptr<BaseConstraint> Couple::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<Couple>(new Couple(this->m_definition));
        copy->m_device = p_device;
        copy->m_rgc_slice = this->m_rgc_slice;
        copy->m_output_dofs = this->m_output_dofs;
        copy->m_input_dofs = this->m_input_dofs;

        if (this->m_input_indices.defined())
        {
            copy->m_input_indices = this->m_input_indices.to(p_device);
            copy->m_output_indices = this->m_output_indices.to(p_device);
            copy->m_offsets = this->m_offsets.to(p_device);
        }
        return copy;
    }
} // namespace torchfea
