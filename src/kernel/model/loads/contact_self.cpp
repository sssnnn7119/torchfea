#include "model/loads/contact_self.h"

#include "detail/tensor_graph.h"
#include "model/assembly.h"

namespace torchfea
{
    using torch::indexing::None;
    using torch::indexing::Slice;
    ContactSelf::ContactSelf(std::string p_instance_name, std::string p_surface_name,
                             const double p_ignore_min_normal, const double p_ignore_max_normal,
                             const double p_initial_detact_ratio, const double p_penalty_distance_f,
                             const double p_penalty_factor_f, const double p_penalty_start_g,
                             const double p_penalty_end_g, const double p_penalty_threshold_h,
                             const double p_penalty_ratio_h, const double p_mesh_size,
                             const int64_t p_pair_batch_size)
        : ContactBase(p_penalty_distance_f, p_penalty_factor_f, p_penalty_start_g, p_penalty_end_g,
                      p_penalty_threshold_h, p_penalty_ratio_h, p_mesh_size, p_pair_batch_size)
    {
        this->m_ignore_min_normal = p_ignore_min_normal;
        this->m_ignore_max_normal = p_ignore_max_normal;
        this->m_initial_detact_ratio = p_initial_detact_ratio;
        this->m_surface_name = std::move(p_surface_name);
        this->m_instance_name = std::move(p_instance_name);
        this->m_surface_name1 = this->m_surface_name2 = this->m_surface_name;
        this->m_instance_name1 = this->m_instance_name2 = this->m_instance_name;
        this->m_is_self_contact = true;
    }
    void ContactSelf::initialize(Assembly &p_assembly)
    {
        this->ContactBase::initialize(p_assembly);
        this->m_is_self_contact = true;
        this->m_surface_name1 = this->m_surface_name2 = this->m_surface_name;
        this->m_instance_name1 = this->m_instance_name2 = this->m_instance_name;
        const auto instance = p_assembly.get_instance(this->m_instance_name);
        this->m_surface_element = instance->get_surfaces().get_elements(this->m_surface_name).at(0);
        this->m_surface_element1 = this->m_surface_element2 = this->m_surface_element;
        this->_filter_point_pairs(*this->m_surface_element, *this->m_surface_element, instance->get_nodes());
    }
    std::vector<torch::Tensor> &ContactSelf::set_required_DoFs(
        std::vector<torch::Tensor> &p_RGC_remain_index) const
    {
        const auto instance = this->get_assembly()->get_instance(this->m_instance_name);
        auto &mask = p_RGC_remain_index.at(instance->m_RGC_index);
        mask.index_fill_(0, this->m_surface_element->m_elems.flatten().to(mask.device(), torch::kLong), true);
        return p_RGC_remain_index;
    }

    void ContactSelf::_filter_point_pairs(const BaseSurface &p_surface_element1,
                                          const BaseSurface &p_surface_element2,
                                          const torch::Tensor &p_nodes1, const torch::Tensor &p_nodes2,
                                          const double p_max_search_length_ratio) const
    {
        this->ContactBase::_filter_point_pairs(p_surface_element1, p_surface_element2, p_nodes1, p_nodes1,
                                               this->m_initial_detact_ratio);
        const torch::NoGradGuard guard;
        const auto initial = this->get_assembly()->get_instance(this->m_instance_name)->get_nodes();
        auto normal = p_surface_element1.get_gaussian_normal(initial);
        normal = normal / normal.norm(2, -1, true);
        const auto position = p_surface_element1.gaussian_points_position(initial);
        std::vector<torch::Tensor> kept;
        for (const auto &pairs : this->m_point_pairs.split(this->_value_batch_size(), 1))
        {
            const auto dm = normal.index({Slice(), None, pairs[0]}) - normal.index({None, Slice(), pairs[1]});
            const auto delta =
                position.index({Slice(), None, pairs[0]}) - position.index({None, Slice(), pairs[1]});
            auto direction = delta / delta.norm(2, -1, true);
            direction = direction / direction.norm(2, -1, true);
            auto t = (-(dm * direction).sum(-1) - this->m_ignore_min_normal) /
                     (this->m_ignore_max_normal - this->m_ignore_min_normal);
            t = t.clamp(0, 1);
            const auto ratio = 6 * t.pow(5) - 15 * t.pow(4) + 10 * t.pow(3);
            kept.push_back(pairs.index({Slice(), ratio.sum(at::IntArrayRef{0, 1}) > 0}));
        }
        if (!kept.empty())
        {
            this->m_point_pairs = torch::cat(kept, 1);
        }
    }
    void ContactSelf::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->ContactBase::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_surface_element);
    }
} // namespace torchfea
