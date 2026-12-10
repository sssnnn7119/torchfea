#include "model/loads/moment.h"

#include "model/assembly.h"

namespace torchfea
{
    using namespace torch::indexing;
    Moment::Moment(std::string p_rp_name, const std::vector<double> &p_moment)
    {
        this->m_rp_name = std::move(p_rp_name);
        this->m_parameters = torch::tensor(p_moment, torch::kDouble);
    }
    torch::Tensor Moment::get_moment() const
    {
        return this->m_parameters;
    }
    void Moment::set_moment(const torch::Tensor &p_value)
    {
        this->m_parameters = p_value.to(torch::kDouble);
    }
    void Moment::initialize(Assembly &p_assembly)
    {
        this->ContinuousLoad::initialize(p_assembly);
        this->m_rp_index = p_assembly.get_reference_point(this->m_rp_name)->m_RGC_index;
        this->m_indices_force =
            torch::arange(p_assembly.m_RGC_list_indexStart.at(this->m_rp_index) + 3,
                          p_assembly.m_RGC_list_indexStart.at(this->m_rp_index) + 6, p_assembly.m_device);
    }
    std::vector<torch::Tensor> Moment::_get_stiffness(const std::vector<torch::Tensor> &p_RGC,
                                                      bool p_if_onlyforce) const
    {
        if (p_if_onlyforce)
        {
            return {this->m_indices_force, this->get_moment()};
        }
        return {this->m_indices_force, this->get_moment(), torch::zeros({2, 0}, torch::kInt), torch::zeros({0})};
    }
    torch::Tensor Moment::_get_potential_energy(const std::vector<torch::Tensor> &p_RGC) const
    {
        return (this->get_moment() * p_RGC.at(this->m_rp_index).index({Slice(3, None)})).sum();
    }
    std::vector<torch::Tensor> &Moment::set_required_DoFs(
        std::vector<torch::Tensor> &p_RGC_remain_index) const
    {
        p_RGC_remain_index.at(this->m_rp_index).index_put_({Slice(3, None)}, true);
        return p_RGC_remain_index;
    }
} // namespace torchfea
