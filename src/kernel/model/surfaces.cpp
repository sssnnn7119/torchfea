#include "model/surfaces.h"

#include "detail/registered_names.h"
#include "detail/tensor_graph.h"

#include "model/part.h"

#include <stdexcept>

namespace torchfea
{
    void Surfaces::initialize(const Part &p_part)
    {
        this->m_surface_elements.clear();
        for (const auto &name : this->keys())
        {
            const auto element_now = p_part.extract_surfaces(name);
            this->m_surface_elements.emplace(name, element_now);
            for (const auto &se : element_now)
            {
                se->initialize(p_part);
                this->m_initialized = true;
            }
        }
    }

    std::vector<std::shared_ptr<BaseSurface>> Surfaces::get_elements(const std::string &p_name) const
    {
        const auto elements = this->m_surface_elements.find(p_name);
        return elements != this->m_surface_elements.end() ? elements->second
                                                          : std::vector<std::shared_ptr<BaseSurface>>{};
    }

    torch::Tensor Surfaces::get_trimesh(const std::string &p_name) const
    {
        const auto surface_elements = this->get_elements(p_name);
        if (surface_elements.empty())
        {
            throw std::invalid_argument("Surface set '" + p_name + "' not found in the model.");
        }
        std::vector<torch::Tensor> triangles;
        for (const auto &se : surface_elements)
        {
            triangles.push_back(se->trimesh());
        }
        return torch::cat(triangles, 0);
    }

    const std::vector<std::pair<torch::Tensor, int64_t>> &Surfaces::operator[](const std::string &p_key) const
    {
        return this->m_surface_dict.at(p_key);
    }
    void Surfaces::setitem(const std::string &p_key, std::vector<std::pair<torch::Tensor, int64_t>> p_value)
    {
        if (this->m_surface_dict.insert_or_assign(p_key, std::move(p_value)).second)
        {
            std::erase(this->m_surface_order, p_key);
            this->m_surface_order.push_back(p_key);
        }
    }
    bool Surfaces::contains(const std::string &p_key) const
    {
        return this->m_surface_dict.contains(p_key);
    }
    std::vector<std::string> Surfaces::keys() const
    {
        return detail::registered_names(this->m_surface_dict, this->m_surface_order);
    }

    void Surfaces::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->Serializable::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_surface_elements);
    }
} // namespace torchfea
