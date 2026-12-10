#include "model/loads/contact.h"

#include "model/assembly.h"

namespace torchfea
{
    Contact::Contact(std::string p_instance_name1, std::string p_instance_name2, std::string p_surface_name1,
                     std::string p_surface_name2, const double p_penalty_distance_f,
                     const double p_penalty_factor_f, const double p_penalty_start_g,
                     const double p_penalty_end_g, const double p_penalty_threshold_h,
                     const double p_penalty_ratio_h, const double p_mesh_size,
                     const int64_t p_pair_batch_size)
        : ContactBase(p_penalty_distance_f, p_penalty_factor_f, p_penalty_start_g, p_penalty_end_g,
                      p_penalty_threshold_h, p_penalty_ratio_h, p_mesh_size, p_pair_batch_size)
    {
        this->m_surface_name1 = std::move(p_surface_name1);
        this->m_surface_name2 = std::move(p_surface_name2);
        this->m_instance_name1 = std::move(p_instance_name1);
        this->m_instance_name2 = std::move(p_instance_name2);
        this->m_is_self_contact = false;
    }
    void Contact::initialize(Assembly &p_assembly)
    {
        this->ContactBase::initialize(p_assembly);
        this->m_is_self_contact = false;
        const auto first = p_assembly.get_instance(this->m_instance_name1);
        const auto second = p_assembly.get_instance(this->m_instance_name2);
        this->m_surface_element1 = first->get_surfaces().get_elements(this->m_surface_name1).at(0);
        this->m_surface_element2 = second->get_surfaces().get_elements(this->m_surface_name2).at(0);
        this->_filter_point_pairs(*this->m_surface_element1, *this->m_surface_element2, first->get_nodes(),
                                  second->get_nodes());
    }
    std::vector<torch::Tensor> &Contact::set_required_DoFs(
        std::vector<torch::Tensor> &p_RGC_remain_index) const
    {
        const auto first = this->get_assembly()->get_instance(this->m_instance_name1);
        const auto second = this->get_assembly()->get_instance(this->m_instance_name2);
        auto &first_mask = p_RGC_remain_index.at(first->m_RGC_index);
        first_mask.index_fill_(0, this->m_surface_element1->m_elems.flatten().to(first_mask.device(), torch::kLong), true);
        auto &second_mask = p_RGC_remain_index.at(second->m_RGC_index);
        second_mask.index_fill_(0, this->m_surface_element2->m_elems.flatten().to(second_mask.device(), torch::kLong), true);
        return p_RGC_remain_index;
    }
} // namespace torchfea
