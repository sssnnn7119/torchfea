#include "model/boundarys/boundary_condition.h"

#include "detail/tensor_graph.h"

#include "model/assembly.h"

namespace torchfea
{
    BoundaryCondition::BoundaryCondition(std::string p_instance_name, std::string p_set_nodes_name,
                                           std::vector<int64_t> p_indexDoF)
    {
        this->m_set_nodes_name = p_set_nodes_name;
        this->m_instance_name = p_instance_name;
        this->m_indexDoF = std::move(p_indexDoF);
    }
    void BoundaryCondition::initialize(Assembly &p_assembly)
    {
        this->BaseBoundary::initialize(p_assembly);
        this->m_index_nodes =
            this->get_assembly()->get_instance(this->m_instance_name)->get_node_sets().at(this->m_set_nodes_name);
        this->m_constraint_index = this->get_assembly()->get_instance(this->m_instance_name)->m_RGC_index;
    }
    std::vector<torch::Tensor> &BoundaryCondition::modify_RGC(std::vector<torch::Tensor> &p_RGC) const
    {
        for (const auto i : this->m_indexDoF)
        {
            p_RGC.at(this->m_constraint_index) = p_RGC.at(this->m_constraint_index).clone();
            p_RGC.at(this->m_constraint_index).index_put_({this->m_index_nodes, i}, 0.0);
        }
        return p_RGC;
    }
    std::vector<torch::Tensor> &BoundaryCondition::set_required_DoFs(
        std::vector<torch::Tensor> &p_RGC_remain_index) const
    {
        for (const auto i : this->m_indexDoF)
        {
            p_RGC_remain_index.at(this->m_constraint_index).index_put_({this->m_index_nodes, i}, false);
        }
        return p_RGC_remain_index;
    }

    void BoundaryCondition::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->BaseBoundary::detach_tensor_attributes(p_graph);
        p_graph.detach_numpy(this->m_index_nodes);
    }
} // namespace torchfea
