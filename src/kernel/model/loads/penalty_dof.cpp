#include "model/loads/penalty_dof.h"

#include "model/assembly.h"
#include "utils/rotation.h"
#include <numeric>

namespace torchfea
{
    using torch::indexing::None;
    using torch::indexing::Slice;

    PenaltyDof::PenaltyDof(std::string p_obj_name, const int64_t p_s, const double p_target,
                             const double p_k, std::string p_obj_type)
        : m_obj_name(std::move(p_obj_name)), m_s(p_s), m_obj_type(std::move(p_obj_type))
    {
        this->m_parameters = torch::tensor({p_k, p_target}, torch::kDouble);
    }
    torch::Tensor PenaltyDof::get_k() const
    {
        return this->m_parameters[0];
    }
    void PenaltyDof::set_k(const torch::Tensor &p_value)
    {
        this->m_parameters[0] = p_value;
    }
    torch::Tensor PenaltyDof::get_target() const
    {
        return this->m_parameters[1];
    }
    void PenaltyDof::set_target(const torch::Tensor &p_value)
    {
        this->m_parameters[1] = p_value;
    }
    std::array<int64_t, 3> PenaltyDof::_locate_object_local_s() const
    {
        const auto obj = this->get_assembly()->get_object(this->m_obj_name, this->m_obj_type);
        const auto rgc_idx = obj->m_RGC_index;
        if (rgc_idx < 0)
        {
            throw std::invalid_argument("Object '" + this->m_obj_name +
                                        "' does not have a valid _RGC_index.");
        }
        const auto &size = this->get_assembly()->m_RGC_size.at(rgc_idx);
        const auto seg_size = std::accumulate(size.begin(), size.end(), int64_t{1}, std::multiplies<>());
        if (this->m_s < 0 || this->m_s >= seg_size)
        {
            throw std::invalid_argument("local s out of range for object '" + this->m_obj_name + "'");
        }
        const auto global_s = this->get_assembly()->m_RGC_list_indexStart.at(rgc_idx) + this->m_s;
        return {rgc_idx, this->m_s, global_s};
    }
    void PenaltyDof::initialize(Assembly &p_assembly)
    {
        this->ContinuousLoad::initialize(p_assembly);
        const auto [rgc_idx, local_flat, global_s] = this->_locate_object_local_s();
        this->m_rgc_list_index = rgc_idx;
        this->m_rgc_local_flat_index = local_flat;
        this->m_global_s = global_s;
        this->m_indices_force = torch::tensor(
            {this->m_global_s}, torch::TensorOptions().device(p_assembly.m_device).dtype(torch::kLong));
    }
    std::pair<torch::Tensor, torch::Tensor> PenaltyDof::_get_params_like(const torch::Tensor &p_ref) const
    {
        const auto k = this->get_k().to(p_ref.options());
        const auto target = this->get_target().to(p_ref.options());
        return {k, target};
    }
    torch::Tensor PenaltyDof::_get_s_now(const std::vector<torch::Tensor> &p_RGC) const
    {
        return p_RGC.at(this->m_rgc_list_index).reshape(-1)[this->m_rgc_local_flat_index];
    }
    std::vector<torch::Tensor> PenaltyDof::_get_stiffness(const std::vector<torch::Tensor> &p_RGC,
                                                           bool p_if_onlyforce) const
    {
        const auto s_now = this->_get_s_now(p_RGC);
        const auto [k, target] = this->_get_params_like(s_now);
        const auto f = k * (target - s_now);
        const auto F_indices = this->m_indices_force;
        const auto F_values = f.reshape(1);
        if (p_if_onlyforce)
        {
            return {F_indices, F_values};
        }
        const auto K_indices = torch::stack({F_indices, F_indices}, 0);
        const auto K_values = (-k).reshape(1);
        return {F_indices, F_values, K_indices, K_values};
    }
    torch::Tensor PenaltyDof::_get_potential_energy(const std::vector<torch::Tensor> &p_RGC) const
    {
        const auto s_now = this->_get_s_now(p_RGC);
        const auto [k, target] = this->_get_params_like(s_now);
        return -0.5 * k * (s_now - target).pow(2);
    }
    std::vector<torch::Tensor> &PenaltyDof::set_required_DoFs(
        std::vector<torch::Tensor> &p_RGC_remain_index) const
    {
        auto arr = p_RGC_remain_index.at(this->m_rgc_list_index).reshape(-1);
        arr[this->m_rgc_local_flat_index] = true;
        return p_RGC_remain_index;
    }
} // namespace torchfea
