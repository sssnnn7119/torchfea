#include "model/part.h"
#include "utils/rotation.h"
#include <utility>

namespace torchfea
{
    Instance::Instance(std::string part_name, std::optional<Tensor> translation, std::optional<Tensor> rotation)
        : part_name(std::move(part_name)), _translation(std::move(translation)), _rotation(std::move(rotation))
    {
    }

    Tensor Instance::nodes(const Tensor &p_nodes) const
    {
        return placed_nodes(p_nodes, _rotation, _translation);
    }

    void Instance::initialize(std::shared_ptr<const Part> p_part, int64_t RGC_index, int64_t p_first_node,
                              const Tensor &p_reference)
    {
        part = std::move(p_part);
        _RGC_requirements.set(p_reference.sizes().vec());
        set_RGC_index(RGC_index);
        _index_start.set(3 * p_first_node);
        if (_rotation && _rotation->count_nonzero().item<int64_t>() != 0)
            rotation_matrix = torchfea::rotation(_rotation->to(p_reference));
    }

    Tensor Instance::potential_energy(at::TensorList RGC) const
    {
        return part->potential_energy(RGC.at(_RGC_index.m_value.value()), rotation_matrix);
    }

    std::vector<Tensor> Instance::structural_stiffness(at::TensorList RGC, bool if_onlyforce) const
    {
        const auto &U = RGC.at(_RGC_index.m_value.value());
        auto response = if_onlyforce ? part->structural_force(U, rotation_matrix)
                                     : part->structural_stiffness(U, rotation_matrix);
        if (response.empty())
            return response;
        const auto index_start = _index_start.m_value.value();
        response[0] = response[0] + index_start;
        if (!if_onlyforce)
            response[2] = response[2] + index_start;
        return response;
    }

    Part::Part(Tensor nodes) : nodes(std::move(nodes)) {}

    void Part::add_element(ElementBlock p_block, std::optional<MaterialRegion> p_region)
    {
        m_element_blocks.emplace_back(std::move(p_block), std::move(p_region));
    }

    void Part::initialize(bool p_with_tangent)
    {
        std::vector<std::shared_ptr<const BaseElement>> initialized;
        initialized.reserve(m_element_blocks.size());
        for (const auto &[block, region] : m_element_blocks)
            initialized.emplace_back(make_element(block, nodes, region, p_with_tangent));
        elems = std::move(initialized);
    }

    Tensor Part::potential_energy(const Tensor &RGC, const std::optional<Tensor> &rotation_matrix) const
    {
        auto energy = nodes.new_zeros({});
        for (const auto &element : elems)
            energy = energy + element->potential_Energy(RGC, rotation_matrix);
        return energy;
    }

    std::vector<Tensor> Part::structural_force(const Tensor &RGC, const std::optional<Tensor> &rotation_matrix) const
    {
        return structural_stiffness(RGC, rotation_matrix, true);
    }

    std::vector<Tensor> Part::structural_stiffness(const Tensor &RGC,
                                                 const std::optional<Tensor> &rotation_matrix) const
    {
        return structural_stiffness(RGC, rotation_matrix, false);
    }

    std::vector<Tensor> Part::structural_stiffness(const Tensor &RGC, const std::optional<Tensor> &rotation_matrix,
                                                bool if_onlyforce) const
    {
        if (elems.empty())
            return {};
        std::vector<Tensor> R_indices, R_values, K_indices, K_values;
        for (const auto &element : elems)
        {
            auto response = element->structural_Force(RGC, rotation_matrix, if_onlyforce);
            R_indices.push_back(std::move(response[0]));
            R_values.push_back(std::move(response[1]));
            if (!if_onlyforce)
            {
                K_indices.push_back(std::move(response[2]));
                K_values.push_back(std::move(response[3]));
            }
        }
        if (if_onlyforce)
            return {at::cat(R_indices), at::cat(R_values)};
        return {at::cat(R_indices), at::cat(R_values), at::cat(K_indices, 1), at::cat(K_values)};
    }
} // namespace torchfea
