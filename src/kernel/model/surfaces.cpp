#include "model/surfaces.h"

#include "detail/tensor_graph.h"

#include "model/part.h"

#include <stdexcept>

namespace torchfea
{
    void Surfaces::initialize(const Part &p_part)
    {
        this->m_surface_elements.clear();
        for (const auto &item : this->m_surface_dict)
        {
            const auto &name = item.key();
            const auto element_now = p_part.extract_surfaces(name);
            this->m_surface_elements.insert(name, element_now);
            for (const auto &se : element_now)
            {
                se->initialize(p_part);
                this->m_initialized = true;
            }
        }
    }

    SurfaceList Surfaces::get_elements(const std::string &p_name) const
    {
        const auto *elements = this->m_surface_elements.find(p_name);
        return elements ? *elements : SurfaceList{};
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

    const SurfaceSet &Surfaces::operator[](const std::string &p_key) const
    {
        return this->m_surface_dict[p_key];
    }
    void Surfaces::setitem(const std::string &p_key, SurfaceSet p_value)
    {
        if (auto *value = this->m_surface_dict.find(p_key))
        {
            *value = std::move(p_value);
        }
        else
        {
            this->m_surface_dict.insert(p_key, std::move(p_value));
        }
    }
    bool Surfaces::contains(const std::string &p_key) const
    {
        return this->m_surface_dict.contains(p_key);
    }
    std::vector<std::string> Surfaces::keys() const
    {
        return this->m_surface_dict.keys();
    }

    void Surfaces::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->Serializable::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_surface_elements);
    }
} // namespace torchfea
