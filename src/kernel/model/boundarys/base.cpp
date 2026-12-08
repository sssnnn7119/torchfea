#include "model/boundarys/base.h"

#include "model/assembly.h"

namespace torchfea
{
    void BaseBoundary::initialize(Assembly &p_assembly)
    {
        this->BaseObj::initialize(p_assembly);
    }
    std::vector<torch::Tensor> &BaseBoundary::set_required_DoFs(
        std::vector<torch::Tensor> &p_RGC_remain_index) const
    {
        return p_RGC_remain_index;
    }
    std::vector<torch::Tensor> &BaseBoundary::modify_RGC(std::vector<torch::Tensor> &p_RGC) const
    {
        return p_RGC;
    }
    std::vector<torch::Tensor> BaseBoundary::modify_R_K(const std::vector<torch::Tensor> &p_RGC,
                                                        const torch::Tensor &p_R0,
                                                        const torch::Tensor &p_K_indices,
                                                        const torch::Tensor &p_K_values,
                                                        bool p_if_onlyforce) const
    {
        if (p_if_onlyforce)
        {
            return {torch::zeros({this->assembly()->m_RGC_list_indexStart.back()})};
        }
        return {torch::zeros({this->assembly()->m_RGC_list_indexStart.back()}),
                torch::zeros({2, 0}, torch::kLong), torch::zeros({0})};
    }
} // namespace torchfea
