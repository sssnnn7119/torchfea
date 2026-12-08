#include "model/constraints/base.h"

#include "model/assembly.h"

namespace torchfea
{
    void BaseConstraint::initialize(Assembly &p_assembly)
    {
        this->BaseObj::initialize(p_assembly);
    }
    torch::Tensor BaseConstraint::get_input_dofs() const
    {
        return torch::empty({0}, torch::kLong);
    }
    torch::Tensor BaseConstraint::get_output_dofs() const
    {
        return torch::empty({0}, torch::kLong);
    }
    std::vector<torch::Tensor> BaseConstraint::modify_R_K(const std::vector<torch::Tensor> &p_RGC,
                                                          const torch::Tensor &p_R0,
                                                          const torch::Tensor &p_K_indices,
                                                          const torch::Tensor &p_K_values,
                                                          bool p_if_onlyforce) const
    {
        const auto R = torch::sparse_coo_tensor(torch::empty({1, 0}, torch::kLong), torch::empty({0}),
                                                {this->assembly()->m_RGC_list_indexStart.back()});
        if (p_if_onlyforce)
        {
            return {R};
        }
        return {R, torch::zeros({2, 0}, torch::kLong), torch::zeros({0})};
    }
} // namespace torchfea
