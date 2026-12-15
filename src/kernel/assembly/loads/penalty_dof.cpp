#include "assembly/loads/penalty_dof.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        const bool registered = LoadDefinition::register_type<PenaltyDofDefinition>();
    } // namespace

    void PenaltyDofDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.text(this->m_obj_name);
        p_out.integer(this->m_local_dof);
        p_out.text(this->m_obj_type);
    }

    std::shared_ptr<const LoadDefinition> PenaltyDofDefinition::read_fields(archive::Reader &p_in)
    {
        const auto obj_name = p_in.text();
        const auto local_dof = p_in.integer();
        const auto obj_type = p_in.text();
        return std::make_shared<PenaltyDofDefinition>(obj_name, local_dof, obj_type);
    }

    std::shared_ptr<BaseLoad> PenaltyDofDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<PenaltyDofDefinition>(*this);
        }
        return std::shared_ptr<PenaltyDof>(new PenaltyDof(std::move(definition)));
    }

    int64_t PenaltyDof::_get_index() const
    {
        const auto assembly = this->get_parent().lock();
        TORCH_CHECK(assembly, "Penalty load has no assembly.");
        const auto &def = this->get_definition();
        std::pair<int64_t, int64_t> slice;
        if (def.m_obj_type == "rp")
        {
            slice = assembly->get_reference_point(def.m_obj_name).get_rgc_slice();
        }
        else if (def.m_obj_type == "instance")
        {
            slice = assembly->get_instance(def.m_obj_name).get_rgc_slice();
        }
        else
        {
            TORCH_CHECK(def.m_obj_type == "auto", "Expected an instance or reference point.");
            slice = assembly->get_rgc_slice(def.m_obj_name);
        }
        const auto [start, end] = slice;
        TORCH_CHECK(def.m_local_dof >= 0 && def.m_local_dof < end - start, "Penalty coordinate out of range.");
        return start + def.m_local_dof;
    }

    void PenaltyDof::set_required_DoFs(std::span<uint8_t> p_mask) const
    {
        p_mask[this->_get_index()] = 1;
    }

    void PenaltyDof::prepare()
    {
        this->m_force_indices =
            torch::tensor({this->_get_index()}, torch::TensorOptions().device(this->m_device).dtype(torch::kLong));
    }

    std::shared_ptr<LoadParameters> PenaltyDof::interpolate_parameters(const LoadParameters *p_start,
                                                                       const LoadParameters &p_target,
                                                                       const double p_alpha) const
    {
        const auto *target = dynamic_cast<const PenaltyDofParameters *>(&p_target);
        const auto *start = dynamic_cast<const PenaltyDofParameters *>(p_start);
        TORCH_CHECK(target && target->m_values.defined() && (!p_start || start), "Expected PenaltyDofParameters.");
        const auto &end = target->m_values;
        // A root ramps stiffness only. Its prescribed coordinate is already the target.
        const auto begin = start ? start->m_values : torch::stack({torch::zeros_like(end[0]), end[1]});
        const auto values = torch::lerp(begin, end, p_alpha);
        return std::make_shared<PenaltyDofParameters>(values[0], values[1]);
    }

    torch::Tensor PenaltyDof::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto values = this->_get_values();
        return -.5 * values[0] * (p_rgc.index_select(0, this->m_force_indices).squeeze(0) - values[1]).square();
    }

    ForceContribution PenaltyDof::get_force(const torch::Tensor &p_rgc) const
    {
        const auto values = this->_get_values();
        return {this->m_force_indices, values[0] * (values[1] - p_rgc.index_select(0, this->m_force_indices))};
    }

    ForceAndTangent PenaltyDof::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return {this->get_force(p_rgc), torch::stack({this->m_force_indices, this->m_force_indices}),
                -this->_get_values().slice(0, 0, 1)};
    }

    std::shared_ptr<BaseLoad> PenaltyDof::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<PenaltyDof>(new PenaltyDof(this->m_definition));
        copy->m_device = p_device;
        copy->m_rgc_slice = this->m_rgc_slice;
        if (this->m_force_indices.defined())
        {
            copy->m_force_indices = this->m_force_indices.to(p_device);
        }

        return copy;
    }
} // namespace torchfea
