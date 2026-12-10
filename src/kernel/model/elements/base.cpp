#include "model/elements/base.h"

#include "detail/registered_names.h"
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

    torch::Tensor BaseElement::get_density() const
    {
        return this->m_density;
    }

    torch::Tensor BaseElement::get_element_labels() const
    {
        return this->m_elems_index.clone();
    }

    torch::Tensor BaseElement::get_connectivity() const
    {
        return this->m_elems.clone();
    }

    torch::Tensor BaseElement::get_gaussian_weights() const
    {
        if (!this->m_gaussian_weight.defined())
        {
            throw std::logic_error("Initialize the element before reading integration weights.");
        }
        return this->m_gaussian_weight.clone();
    }

    void BaseElement::set_density(torch::Tensor p_value)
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

    std::vector<std::shared_ptr<MaterialsBase>> BaseElement::_iter_material_values() const
    {
        std::vector<std::shared_ptr<MaterialsBase>> materials;
        materials.reserve(this->m_materials.size());
        for (const auto &name : detail::registered_names(this->m_materials, this->m_material_order))
        {
            materials.push_back(this->m_materials.at(name));
        }
        return materials;
    }

    MaterialContributions BaseElement::_iter_material_contributions() const
    {
        const auto &assignments = this->m_material_element_indices;
        if (assignments.empty())
        {
            for (const auto &material : this->_iter_material_values())
            {
                co_yield std::make_pair(material, torch::Tensor{});
            }
            co_return;
        }
        for (const auto &name : detail::registered_names(this->m_materials, this->m_material_order))
        {
            const auto &material = this->m_materials.at(name);
            const auto indices = assignments.at(name).to(torch::kCPU, torch::kLong).ravel();
            if (indices.numel())
            {
                co_yield std::make_pair(material, indices);
            }
        }
    }

    void BaseElement::set_materials(const std::map<std::string, std::shared_ptr<MaterialsBase>> &p_mat,
                                    std::optional<std::string> p_name, const torch::Tensor &p_element_indices)
    {
        this->m_materials = p_mat;
        this->m_material_order.clear();
        for (const auto &[name, material] : p_mat)
        {
            this->m_material_order.push_back(name);
        }
        this->m_material_element_indices.clear();
        if (p_element_indices.defined())
        {
            throw std::invalid_argument("element_indices cannot accompany a material dictionary.");
        }
    }

    void BaseElement::set_materials(std::shared_ptr<MaterialsBase> p_mat, std::optional<std::string> p_name,
                                    const torch::Tensor &p_element_indices)
    {
        if (!p_mat)
        {
            throw std::invalid_argument("mat must be MaterialsBase or dict[str, MaterialsBase]");
        }
        if (!p_name)
        {
            p_name = "material-" + std::to_string(this->m_materials.size());
        }
        if (this->m_materials.insert_or_assign(*p_name, p_mat).second)
        {
            std::erase(this->m_material_order, *p_name);
            this->m_material_order.push_back(*p_name);
        }
        if (p_element_indices.defined())
        {
            const auto indices = p_element_indices.to(torch::kCPU, torch::kLong).ravel();
            if ((indices < 0).any().item<bool>() || (indices >= this->m_elems.size(0)).any().item<bool>())
            {
                throw std::invalid_argument("Material '" + *p_name +
                                            "' contains an out-of-range element index.");
            }
            this->m_material_element_indices.insert_or_assign(*p_name,
                                                              std::get<0>(torch::_unique(indices, true)));
        }
    }

    void BaseElement::delete_material(std::optional<std::string> p_name)
    {
        auto &mats = this->m_materials;
        if (!p_name)
        {
            mats.clear();
            this->m_material_order.clear();
            this->m_material_element_indices.clear();
            return;
        }
        if (!mats.contains(*p_name))
        {
            throw std::invalid_argument("Material '" + *p_name + "' not found in this element");
        }
        mats.erase(*p_name);
        std::erase(this->m_material_order, *p_name);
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
        p_graph.detach_numpy(this->m_material_element_indices);
        p_graph.detach(this->m_density);
    }
} // namespace torchfea
