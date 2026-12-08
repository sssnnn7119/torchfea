#include "model/part.h"
#include "utils/rotation.h"
#include <utility>

namespace torchfea
{
    Instance::Instance(std::string p_part_name, std::optional<Tensor> p_translation, std::optional<Tensor> p_rotation)
        : m_part_name(std::move(p_part_name)), m_translation(std::move(p_translation)), m_rotation(std::move(p_rotation))
    {
    }

    Tensor Instance::potential_energy(at::TensorList p_RGC) const
    {
        return this->m_part->potential_energy(p_RGC.at(this->m_RGC_index.value()), this->m_rotation_matrix);
    }

    std::vector<Tensor> Instance::structural_stiffness(at::TensorList p_RGC, bool p_if_onlyforce) const
    {
        const auto &U = p_RGC.at(this->m_RGC_index.value());
        auto response = p_if_onlyforce ? this->m_part->structural_force(U, this->m_rotation_matrix)
                                     : this->m_part->structural_stiffness(U, this->m_rotation_matrix);
        if (response.empty())
            return response;
        const auto index_start = this->m_index_start.value();
        response[0] = response[0] + index_start;
        if (!p_if_onlyforce)
            response[2] = response[2] + index_start;
        return response;
    }

    Tensor Instance::nodes(const Tensor &p_nodes) const
    {
        return placed_nodes(p_nodes, this->m_rotation, this->m_translation);
    }

    void Instance::initialize(std::shared_ptr<const Part> p_part, int64_t p_RGC_index, int64_t p_first_node)
    {
        this->m_part = std::move(p_part);
        this->m_RGC_requirements = this->m_part->m_nodes.sizes().vec();
        this->set_RGC_index(p_RGC_index);
        this->m_index_start = 3 * p_first_node;
        if (this->m_rotation && this->m_rotation->count_nonzero().item<int64_t>() != 0)
            this->m_rotation_matrix = torchfea::rotation(this->m_rotation->to(this->m_part->m_nodes));
    }

    Serializable::Fields Part::_serialize() const
    {
        c10::impl::GenericList elems(c10::AnyType::get());
        for (const auto &element : this->m_elems)
            elems.push_back(Serializable::_serialize_obj(element->_serialize()));
        return {{"nodes", this->m_nodes}, {"elems", c10::IValue(elems)}};
    }

    Part::Part(Tensor p_nodes) : m_nodes(std::move(p_nodes)) {}

    void Part::add_element(ElementBlock p_block, std::optional<MaterialRegion> p_region)
    {
        this->m_element_blocks.emplace_back(std::move(p_block), std::move(p_region));
    }

    void Part::initialize(bool p_with_tangent)
    {
        std::vector<std::shared_ptr<const BaseElement>> initialized;
        initialized.reserve(this->m_element_blocks.size());
        for (const auto &[block, region] : this->m_element_blocks)
            initialized.emplace_back(make_element(block, this->m_nodes, region, p_with_tangent));
        this->m_elems = std::move(initialized);
    }

    Tensor Part::potential_energy(const Tensor &p_RGC, const std::optional<Tensor> &p_rotation_matrix) const
    {
        auto energy = this->m_nodes.new_zeros({});
        for (const auto &element : this->m_elems)
            energy = energy + element->potential_Energy(p_RGC, p_rotation_matrix);
        return energy;
    }

    std::vector<Tensor> Part::structural_force(const Tensor &p_RGC, const std::optional<Tensor> &p_rotation_matrix) const
    {
        return this->structural_stiffness(p_RGC, p_rotation_matrix, true);
    }

    std::vector<Tensor> Part::structural_stiffness(const Tensor &p_RGC,
                                                 const std::optional<Tensor> &p_rotation_matrix) const
    {
        return this->structural_stiffness(p_RGC, p_rotation_matrix, false);
    }

    std::vector<Tensor> Part::structural_stiffness(const Tensor &p_RGC, const std::optional<Tensor> &p_rotation_matrix,
                                                bool p_if_onlyforce) const
    {
        if (this->m_elems.empty())
            return {};
        std::vector<Tensor> R_indices, R_values, K_indices, K_values;
        for (const auto &element : this->m_elems)
        {
            auto response = element->structural_Force(p_RGC, p_rotation_matrix, p_if_onlyforce);
            R_indices.push_back(std::move(response[0]));
            R_values.push_back(std::move(response[1]));
            if (!p_if_onlyforce)
            {
                K_indices.push_back(std::move(response[2]));
                K_values.push_back(std::move(response[3]));
            }
        }
        if (p_if_onlyforce)
            return {at::cat(R_indices), at::cat(R_values)};
        return {at::cat(R_indices), at::cat(R_values), at::cat(K_indices, 1), at::cat(K_values)};
    }
} // namespace torchfea
