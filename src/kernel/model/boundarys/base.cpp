#include "model/boundarys/base.h"

#include "model/assembly.h"

namespace torchfea
{
    std::vector<torch::Tensor> BaseBoundary::modify_R_K(const std::vector<torch::Tensor> &p_RGC,
                                                        const torch::Tensor &p_R0,
                                                        const torch::Tensor &p_K_indices,
                                                        const torch::Tensor &p_K_values,
                                                        bool p_if_onlyforce) const
    {
        if (p_if_onlyforce)
        {
            return {torch::zeros({this->get_assembly()->m_RGC_list_indexStart.back()})};
        }
        return {torch::zeros({this->get_assembly()->m_RGC_list_indexStart.back()}),
                torch::zeros({2, 0}, torch::kLong), torch::zeros({0})};
    }
} // namespace torchfea
