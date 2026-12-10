#include "model/instance.h"

#include "detail/tensor_graph.h"

#include "utils/rotation.h"

namespace torchfea
{

    Instance::Instance(std::string p_part_name, const torch::Tensor &p_translation,
                       const torch::Tensor &p_rotation)
    {
        this->m_part_name = std::move(p_part_name);
        if (p_translation.defined())
        {
            this->m_translation = p_translation.detach().clone();
        }
        else
        {
            this->m_translation = torch::zeros(3);
        }
        if (p_rotation.defined())
        {
            this->m_rotation = p_rotation.detach().clone();
        }
        else
        {
            this->m_rotation = torch::randn(3) * 0.0;
        }
        this->m_rotation_matrix = (this->m_rotation != 0).any().item<bool>()
                                      ? Rotation::from_rotvec(this->m_rotation).as_matrix()
                                      : torch::Tensor{};
    }
    const std::string &Instance::get_exterior_surface() const
    {
        TORCH_CHECK(this->m_part, "Instance is not linked to a Part yet");
        return this->m_part->m_exterior_surface;
    }
    void Instance::set_exterior_surface(const std::string &p_name)
    {
        TORCH_CHECK(this->m_part, "Instance is not linked to a Part yet");
        const auto first = p_name.find_first_not_of(" \t\r\n");
        this->m_part->m_exterior_surface =
            first == std::string::npos ? ""
                                       : p_name.substr(first, p_name.find_last_not_of(" \t\r\n") - first + 1);
    }
    const std::map<std::string, std::shared_ptr<BaseElement>> &Instance::get_elements() const
    {
        TORCH_CHECK(this->m_part);
        return this->m_part->m_elems;
    }
    torch::Tensor Instance::get_nodes() const
    {
        TORCH_CHECK(this->m_part);
        return this->_transform(this->m_part->m_nodes, this->m_rotation) + this->m_translation.unsqueeze(0);
    }

    torch::Tensor Instance::get_translation() const
    {
        return this->m_translation.clone();
    }

    torch::Tensor Instance::get_rotation() const
    {
        return this->m_rotation.clone();
    }

    torch::Tensor Instance::get_rotation_matrix() const
    {
        return this->m_rotation_matrix.defined() ? this->m_rotation_matrix.clone()
                                                : torch::eye(3, this->m_rotation.options());
    }
    const Surfaces &Instance::get_surfaces() const
    {
        TORCH_CHECK(this->m_part);
        return this->m_part->m_surfaces;
    }
    const std::map<std::string, torch::Tensor> &Instance::get_node_sets() const
    {
        TORCH_CHECK(this->m_part);
        return this->m_part->m_set_nodes;
    }
    torch::Tensor Instance::_transform(torch::Tensor p_vector0, const torch::Tensor &p_rotation_vector)
    {
        p_vector0 = p_vector0.view({-1, 3});
        if (!p_rotation_vector.defined())
        {
            return p_vector0;
        }
        return Rotation::from_rotvec(p_rotation_vector.to(p_vector0)).apply(p_vector0);
    }
    std::vector<torch::Tensor> &Instance::set_required_DoFs(
        std::vector<torch::Tensor> &p_RGC_remain_index) const
    {
        for (const auto &name : this->m_part->get_element_names())
        {
            const auto &e = this->m_part->m_elems.at(name);
            p_RGC_remain_index.at(this->m_RGC_index) =
                e->set_required_DoFs(p_RGC_remain_index.at(this->m_RGC_index));
        }
        return p_RGC_remain_index;
    }
    std::vector<torch::Tensor> &Instance::refine_RGC(std::vector<torch::Tensor> &p_RGC) const
    {
        auto &RGC_out = p_RGC;
        RGC_out.at(this->m_RGC_index) = this->m_part->refine_RGC(p_RGC.at(this->m_RGC_index));
        return RGC_out;
    }
    torch::Tensor Instance::potential_energy(const std::vector<torch::Tensor> &p_RGC) const
    {
        return this->m_part->potential_energy(p_RGC.at(this->m_RGC_index), this->m_rotation_matrix);
    }
    std::vector<torch::Tensor> Instance::structural_stiffness(const std::vector<torch::Tensor> &p_RGC,
                                                              const bool p_if_onlyforce) const
    {
        if (p_if_onlyforce)
        {
            const auto [R_indices, R_values] =
                this->m_part->structural_force(p_RGC.at(this->m_RGC_index), this->m_rotation_matrix);
            return {R_indices + this->m_index_start, R_values};
        }
        const auto [R_indices, R_values, K_indices, K_values] =
            this->m_part->structural_stiffness(p_RGC.at(this->m_RGC_index), this->m_rotation_matrix);
        return {R_indices + this->m_index_start, R_values, K_indices + this->m_index_start, K_values};
    }
    std::vector<std::shared_ptr<BaseSurface>> Instance::extract_surfaces(const std::string &p_name) const
    {
        return this->m_part->extract_surfaces(p_name);
    }
    void Instance::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->BaseObj::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_part);
        p_graph.detach(this->m_translation);
        p_graph.detach(this->m_rotation);
        p_graph.detach(this->m_rotation_matrix);
    }
} // namespace torchfea
