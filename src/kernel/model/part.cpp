#include "model/part.h"

#include "detail/registered_names.h"
#include "detail/tensor_graph.h"

#include <stdexcept>
#include <vector>

namespace torchfea
{
    SurfacePartReference::SurfacePartReference(const Part &p_part) : m_part(&p_part)
    {
    }

    torch::Tensor SurfacePartReference::get_nodes() const
    {
        const std::lock_guard lock(this->m_mutex);
        return this->m_part ? this->m_part->m_nodes : this->m_retained_nodes;
    }

    Part::Part(torch::Tensor p_nodes)
        : m_nodes(std::move(p_nodes)), m_surface_reference(std::make_shared<SurfacePartReference>(*this))
    {
    }
    Part::~Part()
    {
        // Python faces retain their parent. Keep the last node tensor (and its graph)
        // for independently retained faces without a C++ Part-to-surface ownership cycle.
        const std::lock_guard lock(this->m_surface_reference->m_mutex);
        this->m_surface_reference->m_retained_nodes = std::move(this->m_nodes);
        this->m_surface_reference->m_part = nullptr;
    }

    std::vector<std::string> Part::get_element_names() const
    {
        return detail::registered_names(this->m_elems, this->m_element_order);
    }

    std::vector<std::string> Part::get_node_set_names() const
    {
        return detail::registered_names(this->m_set_nodes, this->m_node_set_order);
    }

    std::vector<std::string> Part::get_element_set_names() const
    {
        return detail::registered_names(this->m_set_elements, this->m_element_set_order);
    }

    std::vector<std::string> Part::get_surface_set_names() const
    {
        return this->m_surfaces.keys();
    }

    const std::string &Part::get_exterior_surface() const
    {
        return this->m_exterior_surface;
    }

    void Part::set_exterior_surface(const std::string &p_name)
    {
        const auto first = p_name.find_first_not_of(" \t\r\n");
        this->m_exterior_surface = first == std::string::npos
                                      ? ""
                                      : p_name.substr(first, p_name.find_last_not_of(" \t\r\n") - first + 1);
    }

    void Part::initialize()
    {
        for (const auto &name : this->get_element_names())
        {
            const auto &e = this->m_elems.at(name);
            e->initialize(this->m_nodes);
        }
        this->m_surfaces.initialize(*this);
    }
    std::string Part::add_element(std::shared_ptr<BaseElement> p_element, std::optional<std::string> p_name)
    {
        if (!p_name)
        {
            auto number = this->m_elems.size();
            while (this->m_elems.contains("element-" + std::to_string(number)))
            {
                ++number;
            }
            p_name = "element-" + std::to_string(number);
        }
        if (this->m_elems.insert_or_assign(*p_name, std::move(p_element)).second)
        {
            std::erase(this->m_element_order, *p_name);
            this->m_element_order.push_back(*p_name);
        }
        return *p_name;
    }
    void Part::delete_element(const std::string &p_name)
    {
        if (this->m_elems.contains(p_name))
        {
            this->m_elems.erase(p_name);
            std::erase(this->m_element_order, p_name);
        }
        else
        {
            throw std::invalid_argument("Element '" + p_name + "' not found in the model.");
        }
    }
    std::string Part::add_node_set(const std::string &p_name, torch::Tensor p_node_indices)
    {
        p_node_indices = p_node_indices.cpu();
        if (this->m_set_nodes.insert_or_assign(p_name, p_node_indices).second)
        {
            std::erase(this->m_node_set_order, p_name);
            this->m_node_set_order.push_back(p_name);
        }
        return p_name;
    }
    void Part::delete_node_set(const std::string &p_name)
    {
        if (this->m_set_nodes.contains(p_name))
        {
            this->m_set_nodes.erase(p_name);
            std::erase(this->m_node_set_order, p_name);
        }
        else
        {
            throw std::invalid_argument("Node set '" + p_name + "' not found in the model.");
        }
    }
    std::string Part::add_element_set(const std::string &p_name, const torch::Tensor &p_element_indices)
    {
        const auto element_indices = p_element_indices.detach().cpu();
        if (this->m_set_elements.insert_or_assign(p_name, element_indices.to(torch::kLong).ravel()).second)
        {
            std::erase(this->m_element_set_order, p_name);
            this->m_element_set_order.push_back(p_name);
        }
        return p_name;
    }
    void Part::delete_element_set(const std::string &p_name)
    {
        if (!this->m_set_elements.contains(p_name))
        {
            throw std::invalid_argument("Element set '" + p_name + "' not found in the model.");
        }
        this->m_set_elements.erase(p_name);
        std::erase(this->m_element_set_order, p_name);
    }
    std::string Part::add_surface_set(const std::string &p_name,
                                      std::vector<std::pair<torch::Tensor, int64_t>> p_elements)
    {
        if (p_name == this->m_exterior_surface && this->m_surfaces.contains(p_name))
        {
            throw std::invalid_argument("Part exterior surface '" + p_name + "' cannot be overwritten.");
        }
        this->m_surfaces.setitem(p_name, std::move(p_elements));
        this->m_surfaces.m_initialized = false;
        return p_name;
    }
    void Part::delete_surface_set(const std::string &p_name)
    {
        if (p_name == this->m_exterior_surface)
        {
            throw std::invalid_argument("Part exterior surface '" + p_name + "' cannot be deleted.");
        }
        if (this->m_surfaces.contains(p_name))
        {
            // The baseline _Surfaces implements __setitem__ but has no __delitem__.
            throw std::logic_error("_Surfaces does not support item deletion.");
        }
        else
        {
            throw std::out_of_range("Surface set '" + p_name + "' not found in the model.");
        }
    }
    torch::Tensor Part::refine_RGC(const torch::Tensor &p_RGC) const
    {
        auto RGC_out = p_RGC;
        for (const auto &name : this->get_element_names())
        {
            const auto &e = this->m_elems.at(name);
            RGC_out = e->refine_RGC(RGC_out, this->m_nodes);
        }
        return RGC_out;
    }
    std::vector<std::shared_ptr<BaseSurface>> Part::extract_surfaces(const std::string &p_name) const
    {
        std::vector<std::shared_ptr<BaseSurface>> surface;
        std::optional<int64_t> surf_ind;
        for (const auto &surf_index : this->m_surfaces[p_name])
        {
            const auto &elem_ind = surf_index.first;
            surf_ind = surf_index.second;
            for (const auto &name : this->get_element_names())
            {
                const auto &e = this->m_elems.at(name);
                const auto &block = dynamic_cast<const Element3D &>(*e);
                const auto s_now = block.extract_surface(*surf_ind, elem_ind);
                surface.insert(surface.end(), s_now.begin(), s_now.end());
            }
        }
        if (surface.empty())
        {
            if (!surf_ind)
            {
                throw std::logic_error("Surface set contains no face groups.");
            }
            throw std::invalid_argument("Surface " + std::to_string(*surf_ind) + " not found in the model.");
        }
        else
        {
            return merge_surfaces(surface);
        }
    }
    torch::Tensor Part::potential_energy(const torch::Tensor &p_RGC,
                                         const torch::Tensor &p_rotation_matrix) const
    {
        auto p = torch::tensor(0., torch::TensorOptions().device(p_RGC.device()));
        for (const auto &name : this->get_element_names())
        {
            const auto &e = this->m_elems.at(name);
            p = p + e->potential_Energy(p_RGC, p_rotation_matrix);
        }
        return p;
    }
    std::array<torch::Tensor, 4> Part::structural_stiffness(const torch::Tensor &p_RGC,
                                                            const torch::Tensor &p_rotation_matrix) const
    {
        std::vector<torch::Tensor> K_values_list;
        std::vector<torch::Tensor> K_indices_list;
        std::vector<torch::Tensor> R_values_list;
        std::vector<torch::Tensor> R_indices_list;
        for (const auto &name : this->get_element_names())
        {
            const auto &e = this->m_elems.at(name);
            const auto result = e->structural_Force(p_RGC, p_rotation_matrix);
            const auto &Ra_indice = result[0];
            const auto &Ra_values = result[1];
            const auto &Ka_indice = result[2];
            const auto &Ka_value = result[3];
            K_values_list.push_back(Ka_value);
            K_indices_list.push_back(Ka_indice);
            R_values_list.push_back(Ra_values);
            R_indices_list.push_back(Ra_indice);
        }
        const auto K_indices = torch::cat(K_indices_list, 1);
        const auto K_values = torch::cat(K_values_list, 0);
        const auto R_indices = torch::cat(R_indices_list, 0);
        const auto R_values = torch::cat(R_values_list, 0);
        return {R_indices, R_values, K_indices, K_values};
    }
    std::array<torch::Tensor, 2> Part::structural_force(const torch::Tensor &p_RGC,
                                                        const torch::Tensor &p_rotation_matrix) const
    {
        std::vector<torch::Tensor> R_values_list;
        std::vector<torch::Tensor> R_indices_list;
        for (const auto &name : this->get_element_names())
        {
            const auto &e = this->m_elems.at(name);
            const auto result = e->structural_Force(p_RGC, p_rotation_matrix, true);
            const auto &Ra_indice = result[0];
            const auto &Ra_values = result[1];
            R_values_list.push_back(Ra_values);
            R_indices_list.push_back(Ra_indice);
        }
        const auto R_indices = torch::cat(R_indices_list, 0);
        const auto R_values = torch::cat(R_values_list, 0);
        return {R_indices, R_values};
    }
    void Part::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->Serializable::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_nodes);
        p_graph.detach(this->m_elems);
        p_graph.detach_numpy(this->m_set_nodes);
        p_graph.detach_numpy(this->m_set_elements);
        p_graph.detach(this->m_surfaces);
        p_graph.detach(this->m_mid_pt_idxmap_torch);
    }
} // namespace torchfea
