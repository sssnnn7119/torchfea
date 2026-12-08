#include "model/loads/base.h"

namespace torchfea
{
    size_t load_parameter_count(LoadKind p_kind)
    {
        switch (p_kind)
        {
        case LoadKind::pressure:
            return 1;
        case LoadKind::body_force:
        case LoadKind::concentrated_force:
        case LoadKind::moment:
            return 3;
        case LoadKind::penalty_dof:
        case LoadKind::spring_rp_rp:
            return 2;
        case LoadKind::spring_rp_point:
            return 5;
        case LoadKind::single_dof_joint:
            return 10;
        case LoadKind::spherical_joint:
            return 4;
        case LoadKind::contact:
        case LoadKind::contact_self:
            return 6;
        }
        throw std::invalid_argument("Unknown load kind");
    }

    BaseLoad::BaseLoad(Tensor p_parameters)
        : m_indices_matrix(at::empty({2, 0}, at::kLong)), m_index_matrix_coalesce(at::empty({0}, at::kLong)),
          m_parameters(std::move(p_parameters))
    {
    }

    std::span<const double> BaseLoad::values() const
    {
        TORCH_CHECK(this->m_parameters.device().is_cpu() && this->m_parameters.is_contiguous(),
                    "Numerical load parameters must be contiguous CPU tensors");
        return {this->m_parameters.const_data_ptr<double>(), static_cast<size_t>(this->m_parameters.numel())};
    }

    void BaseLoad::set_parameters(Tensor p_parameters)
    {
        TORCH_CHECK_VALUE(p_parameters.dim() == 1 && p_parameters.numel() == this->m_parameters.numel(),
                          "Invalid working load parameters");
        this->m_parameters = std::move(p_parameters);
    }

    Serializable::Fields BaseLoad::_serialize() const
    {
        auto fields = this->BaseObj::_serialize();
        fields.emplace("_parameters", this->m_parameters);
        return fields;
    }

    std::vector<Tensor> BaseLoad::get_stiffness(at::TensorList p_RGC, bool p_if_onlyforce) const
    {
        return this->_get_stiffness(p_RGC, p_if_onlyforce);
    }

    Tensor BaseLoad::get_potential_energy(at::TensorList p_RGC) const
    {
        return this->_get_potential_energy(p_RGC);
    }

    Tensor BaseLoad::get_F0()
    {
        throw std::logic_error("get_F0 is not implemented for this load");
    }

    void ContinuousLoad::continuation_factor(std::variant<double, Tensor> p_value)
    {
        if (std::holds_alternative<Tensor>(p_value))
            TORCH_CHECK_VALUE(std::get<Tensor>(p_value).numel() == 1, "continuation_factor must be a scalar");
        this->m_continuation_factor = std::move(p_value);
    }

    std::vector<Tensor> ContinuousLoad::get_stiffness(at::TensorList p_RGC, bool p_if_onlyforce) const
    {
        auto response = this->BaseLoad::get_stiffness(p_RGC, p_if_onlyforce);
        if (response.empty())
            return response;
        response[1] = response[1] * this->_factor_like(response[1]);
        if (!p_if_onlyforce)
            response[3] = response[3] * this->_factor_like(response[3]);
        return response;
    }

    Tensor ContinuousLoad::get_potential_energy(at::TensorList p_RGC) const
    {
        const auto energy = this->BaseLoad::get_potential_energy(p_RGC);
        return energy.defined() ? energy * this->_factor_like(energy) : energy;
    }

    Tensor ContinuousLoad::_factor_like(const Tensor &p_reference) const
    {
        if (std::holds_alternative<Tensor>(this->m_continuation_factor))
            return std::get<Tensor>(this->m_continuation_factor).to(p_reference);
        return at::scalar_tensor(std::get<double>(this->m_continuation_factor), p_reference.options());
    }

} // namespace torchfea
