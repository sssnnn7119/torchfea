#include "model/elements/base.h"

#include "detail/tensor_graph.h"

#include <stdexcept>

namespace torchfea
{
    BaseElement::BaseElement(torch::Tensor p_elems_index, torch::Tensor p_elems, ElementClassData &p_cls)
        : m_cls(p_cls)
    {
        this->m_elems_index = p_elems_index;
        this->m_elems = p_elems;

        auto &cls = this->m_cls;
        for (size_t i = 0; i < cls.m_shape_function.size(); ++i)
        {
            cls.m_shape_function[i] =
                cls.m_shape_function[i].to(p_elems.device()).to(c10::get_default_dtype_as_scalartype());
        }
        cls.m_gaussian_weight_ref =
            cls.m_gaussian_weight_ref.to(p_elems.device()).to(c10::get_default_dtype_as_scalartype());
        cls.m_gaussian_coordinates =
            cls.m_gaussian_coordinates.to(p_elems.device()).to(c10::get_default_dtype_as_scalartype());
    }

    torch::Tensor BaseElement::density() const
    {
        return this->m_density;
    }

    void BaseElement::density(torch::Tensor p_value)
    {
        this->m_density = p_value;
    }

    void BaseElement::initialize(const torch::Tensor &p_nodes)
    {
    }

    torch::Tensor BaseElement::refine_RGC(const torch::Tensor &p_RGC, const torch::Tensor &p_nodes) const
    {
        return p_RGC;
    }

    MaterialContributions BaseElement::_iter_material_contributions() const
    {
        const auto &assignments = this->m_material_element_indices;
        if (assignments.is_empty())
        {
            for (const auto &material : this->_iter_material_values())
            {
                co_yield MaterialContributions::Value(material, torch::Tensor{});
            }
            co_return;
        }
        for (const auto &item : this->m_materials)
        {
            const auto &name = item.key();
            const auto &material = item.value();
            const auto indices = assignments[name].to(torch::kCPU, torch::kLong).ravel();
            if (indices.numel())
            {
                co_yield MaterialContributions::Value(material, indices);
            }
        }
    }

    void BaseElement::set_materials(const MaterialMap &p_mat, std::optional<std::string> p_name,
                                    const torch::Tensor &p_element_indices)
    {
        this->m_materials = p_mat;
        this->m_material_element_indices.clear();
        if (p_element_indices.defined())
        {
            throw std::invalid_argument("element_indices cannot accompany a material dictionary.");
        }
    }

    void BaseElement::set_materials(std::shared_ptr<Materials_Base> p_mat, std::optional<std::string> p_name,
                                    const torch::Tensor &p_element_indices)
    {
        if (!p_mat)
        {
            throw std::invalid_argument("mat must be Materials_Base or dict[str, Materials_Base]");
        }
        if (!p_name)
        {
            p_name = "material-" + std::to_string(this->m_materials.size());
        }
        if (this->m_materials.contains(*p_name))
        {
            this->m_materials[*p_name] = p_mat;
        }
        else
        {
            this->m_materials.insert(*p_name, p_mat);
        }
        if (p_element_indices.defined())
        {
            const auto indices = p_element_indices.to(torch::kCPU, torch::kLong).ravel();
            if ((indices < 0).any().item<bool>() || (indices >= this->m_elems.size(0)).any().item<bool>())
            {
                throw std::invalid_argument("Material '" + *p_name +
                                            "' contains an out-of-range element index.");
            }
            if (this->m_material_element_indices.contains(*p_name))
            {
                this->m_material_element_indices[*p_name] = std::get<0>(torch::_unique(indices, true));
            }
            else
            {
                this->m_material_element_indices.insert(*p_name, std::get<0>(torch::_unique(indices, true)));
            }
        }
    }

    void BaseElement::delete_material(std::optional<std::string> p_name)
    {
        auto &mats = this->m_materials;
        if (!p_name)
        {
            mats.clear();
            this->m_material_element_indices.clear();
            return;
        }
        if (!mats.contains(*p_name))
        {
            throw std::invalid_argument("Material '" + *p_name + "' not found in this element");
        }
        mats.erase(*p_name);
        if (this->m_material_element_indices.contains(*p_name))
        {
            this->m_material_element_indices.erase(*p_name);
        }
    }
    void BaseElement::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->Serializable::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_shape_function_gaussian);
        p_graph.detach(this->m_gaussian_weight);
        p_graph.detach(this->m_elems_index);
        p_graph.detach(this->m_elems);
        p_graph.detach(this->m_materials);
        p_graph.detach(this->m_material_element_indices);
        p_graph.detach(this->m_density);
    }
} // namespace torchfea
