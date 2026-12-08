#include "model/boundarys/boundary_condition_rp.h"

#include "model/assembly.h"

namespace torchfea
{
    Boundary_Condition_RP::Boundary_Condition_RP(std::string p_rp_name, std::vector<int64_t> p_indexDoF)
    {
        this->m_rp_name = p_rp_name;
        this->m_indexDoF = std::move(p_indexDoF);
    }
    void Boundary_Condition_RP::initialize(Assembly &p_assembly)
    {
        this->BaseBoundary::initialize(p_assembly);
        this->m_constraint_index = this->assembly()->get_reference_point(this->m_rp_name)->m_RGC_index;
    }
    std::vector<torch::Tensor> &Boundary_Condition_RP::modify_RGC(std::vector<torch::Tensor> &p_RGC) const
    {
        for (const auto i : this->m_indexDoF)
        {
            p_RGC.at(this->m_constraint_index) = p_RGC.at(this->m_constraint_index).clone();
            p_RGC.at(this->m_constraint_index).index_put_({i}, 0.0);
        }
        return p_RGC;
    }
    std::vector<torch::Tensor> &Boundary_Condition_RP::set_required_DoFs(
        std::vector<torch::Tensor> &p_RGC_remain_index) const
    {
        for (const auto i : this->m_indexDoF)
        {
            p_RGC_remain_index.at(this->m_constraint_index).index_put_({i}, false);
        }
        return p_RGC_remain_index;
    }

} // namespace torchfea
