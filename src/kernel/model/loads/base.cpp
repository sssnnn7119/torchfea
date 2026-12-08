#include "model/loads/base.h"

#include "detail/tensor_graph.h"

namespace torchfea
{
    BaseLoad::BaseLoad()
    {
        this->m_indices_matrix = torch::zeros({2, 0}, torch::kInt);
        this->m_index_matrix_coalesce = torch::zeros({0}, torch::kInt);
        this->m_parameters = torch::zeros({0}, torch::kDouble);
    }
    void BaseLoad::initialize(Assembly &p_assembly)
    {
        this->BaseObj::initialize(p_assembly);
    }
    std::vector<torch::Tensor> BaseLoad::get_stiffness(const std::vector<torch::Tensor> &p_RGC,
                                                       bool p_if_onlyforce) const
    {
        return this->_get_stiffness(p_RGC, p_if_onlyforce);
    }
    torch::Tensor BaseLoad::get_potential_energy(const std::vector<torch::Tensor> &p_RGC) const
    {
        return this->_get_potential_energy(p_RGC);
    }
    std::vector<torch::Tensor> BaseLoad::_get_stiffness(const std::vector<torch::Tensor> &p_RGC,
                                                        bool p_if_onlyforce) const
    {
        throw std::logic_error("_get_stiffness method not implemented");
    }
    torch::Tensor BaseLoad::_get_potential_energy(const std::vector<torch::Tensor> &p_RGC) const
    {
        throw std::logic_error("get_potential_energy method not implemented");
    }
    void BaseLoad::get_F0()
    {
        throw std::logic_error("get_F0 method not implemented");
    }
    void BaseLoad::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->BaseObj::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_indices_matrix);
        p_graph.detach(this->m_indices_force);
        p_graph.detach(this->m_index_matrix_coalesce);
        p_graph.detach(this->m_parameters);
    }
} // namespace torchfea
