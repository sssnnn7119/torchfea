#include "model/loads/base.h"

namespace torchfea
{
    size_t load_parameter_count(LoadKind kind)
    {
        switch (kind)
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
        : _indices_matrix(at::empty({2, 0}, at::kLong)), _index_matrix_coalesce(at::empty({0}, at::kLong)),
          _parameters(std::move(p_parameters))
    {
    }

    std::span<const double> BaseLoad::values() const
    {
        TORCH_CHECK(_parameters.device().is_cpu() && _parameters.is_contiguous(),
                    "Numerical load parameters must be contiguous CPU tensors");
        return {_parameters.const_data_ptr<double>(), static_cast<size_t>(_parameters.numel())};
    }

    std::map<std::string, c10::IValue> BaseLoad::_serialize() const
    {
        auto fields = BaseObj::_serialize();
        fields.emplace("_parameters", _parameters);
        return fields;
    }

    void BaseLoad::set_parameters(Tensor p_parameters)
    {
        TORCH_CHECK_VALUE(p_parameters.dim() == 1 && p_parameters.numel() == _parameters.numel(),
                          "Invalid working load parameters");
        _parameters = std::move(p_parameters);
    }

    std::vector<Tensor> BaseLoad::get_stiffness(at::TensorList RGC, bool if_onlyforce) const
    {
        return _get_stiffness(RGC, if_onlyforce);
    }

    Tensor BaseLoad::get_potential_energy(at::TensorList RGC) const
    {
        return _get_potential_energy(RGC);
    }

    Tensor BaseLoad::get_F0()
    {
        throw std::logic_error("get_F0 is not implemented for this load");
    }

    void ContinuousLoad::continuation_factor(std::variant<double, Tensor> value)
    {
        if (std::holds_alternative<Tensor>(value))
            TORCH_CHECK_VALUE(std::get<Tensor>(value).numel() == 1, "continuation_factor must be a scalar");
        _continuation_factor = std::move(value);
    }

    std::vector<Tensor> ContinuousLoad::get_stiffness(at::TensorList RGC, bool if_onlyforce) const
    {
        auto response = BaseLoad::get_stiffness(RGC, if_onlyforce);
        if (response.empty())
            return response;
        response[1] = response[1] * _factor_like(response[1]);
        if (!if_onlyforce)
            response[3] = response[3] * _factor_like(response[3]);
        return response;
    }

    Tensor ContinuousLoad::get_potential_energy(at::TensorList RGC) const
    {
        const auto energy = BaseLoad::get_potential_energy(RGC);
        return energy.defined() ? energy * _factor_like(energy) : energy;
    }

    Tensor ContinuousLoad::_factor_like(const Tensor &reference) const
    {
        if (std::holds_alternative<Tensor>(_continuation_factor))
            return std::get<Tensor>(_continuation_factor).to(reference);
        return at::scalar_tensor(std::get<double>(_continuation_factor), reference.options());
    }

} // namespace torchfea
