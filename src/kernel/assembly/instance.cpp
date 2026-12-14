#include "assembly/instance.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"
#include "utils/rotation.h"

namespace torchfea
{
    void InstanceDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.text(this->m_part_name);
        p_out.tensor(this->m_parameters.m_translation);
        p_out.tensor(this->m_parameters.m_rotation);
    }

    std::shared_ptr<const InstanceDefinition> InstanceDefinition::deserialize(archive::Reader &p_in)
    {
        const auto part = p_in.text();
        return std::make_shared<InstanceDefinition>(part, InstanceParameters{p_in.tensor(), p_in.tensor()});
    }

    std::shared_ptr<Instance> InstanceDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<InstanceDefinition>(*this);
        }
        return std::shared_ptr<Instance>(new Instance(std::move(definition)));
    }

    namespace
    {
        /// Converts an optional CPU rotation vector to the reference placement matrix.
        /// @param[in] p_rotation Rotation vector in radians, or undefined for identity.
        /// @return Independent float64 matrix with the placement gradient history.
        torch::Tensor placement_rotation(const torch::Tensor &p_rotation)
        {
            if (!p_rotation.defined())
            {
                return torch::eye(3, torch::kDouble);
            }
            TORCH_CHECK(p_rotation.sizes() == at::IntArrayRef{3} && p_rotation.is_floating_point(),
                        "Expected a floating rotation vector [3].");
            return torch::linalg_matrix_exp(skew_symmetric(p_rotation.to(torch::kDouble)));
        }

        /// Resolves the reference translation of a CPU placement.
        /// @param[in] p_translation Translation vector, or undefined for zero.
        /// @return Independent float64 translation with the placement gradient history.
        torch::Tensor placement_translation(const torch::Tensor &p_translation)
        {
            if (!p_translation.defined())
            {
                return torch::zeros({3}, torch::kDouble);
            }
            TORCH_CHECK(p_translation.sizes() == at::IntArrayRef{3} && p_translation.is_floating_point(),
                        "Expected floating translation [3].");
            return p_translation.to(torch::kDouble).clone();
        }
    } // namespace

    void Instance::prepare()
    {
        this->m_rotation_matrix = placement_rotation(this->m_parameters->m_rotation);
        this->m_translation = placement_translation(this->m_parameters->m_translation);
    }

    ElementDofs Instance::get_element_rgc_indices(const std::string &p_name) const
    {
        auto indices = this->get_part().get_element(p_name).get_local_rgc_indices();
        const auto offset = this->get_rgc_slice().first;
        for (auto &index : indices.m_indices)
        {
            index += offset;
        }
        return indices;
    }

    ElementDofs Instance::get_element_gc_indices(const std::string &p_name) const
    {
        auto indices = this->get_element_rgc_indices(p_name);
        for (auto &index : indices.m_indices)
        {
            index = this->m_layout->m_inverse.at(index);
        }
        return indices;
    }

    uint64_t Instance::_get_required_rgc_dofs() const
    {
        return 3 * static_cast<uint64_t>(this->get_part().get_node_count());
    }

    void Instance::set_required_DoFs(std::span<uint8_t> p_mask) const
    {
        const auto [start, end] = this->get_rgc_slice();
        auto local = p_mask.subspan(start, end - start);
        this->get_part().set_required_DoFs(local);
    }

    void Instance::set_surface_dofs(const std::string &p_name, std::span<uint8_t> p_mask) const
    {
        const auto [start, end] = this->get_rgc_slice();
        auto local = p_mask.subspan(start, end - start);
        this->get_part().set_surface_dofs(p_name, local);
    }

    std::shared_ptr<const Part> Instance::get_shared_part() const
    {
        const auto part = this->m_part.lock();
        TORCH_CHECK(part, "The instance part is unbound or has expired.");
        return part;
    }

    torch::Tensor Instance::get_nodes(const torch::Tensor &p_indices) const
    {
        const at::AutoGradMode guard(true);
        const auto part = this->get_shared_part();
        const bool prepared = this->m_rotation_matrix.defined();
        auto nodes = prepared ? part->m_nodes : part->get_reference_nodes();
        if (p_indices.defined())
        {
            nodes = nodes.index_select(0, p_indices);
        }
        const auto rotation = prepared ? this->m_rotation_matrix : this->get_rotation_matrix();
        const auto translation = prepared ? this->m_translation : this->get_translation();
        return nodes.matmul(rotation.t()) + translation;
    }

    torch::Tensor Instance::get_node_rgc_indices(const torch::Tensor &p_indices) const
    {
        const auto xyz = torch::arange(3, p_indices.options());
        return (p_indices.unsqueeze(1) * 3 + xyz + this->get_rgc_slice().first).flatten();
    }

    torch::Tensor Instance::get_rotation_matrix() const
    {
        const at::AutoGradMode guard(true);
        return this->m_rotation_matrix.defined() ? this->m_rotation_matrix.clone()
                                                 : placement_rotation(this->m_parameters->m_rotation);
    }

    torch::Tensor Instance::get_translation() const
    {
        const at::AutoGradMode guard(true);
        return this->m_translation.defined() ? this->m_translation.clone()
                                             : placement_translation(this->m_parameters->m_translation);
    }

    torch::Tensor Instance::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto local = this->get_local_displacement(p_rgc);
        auto energy = torch::zeros({}, p_rgc.options());
        const auto part = this->get_shared_part();
        for (const auto &[name, block] : part->m_elements)
        {
            energy = energy + block->get_potential_energy(local);
        }
        return energy;
    }

    torch::Tensor Instance::get_local_displacement(const torch::Tensor &p_rgc) const
    {
        const auto [start, end] = this->get_rgc_slice();
        const auto rotation = this->m_rotation_matrix.defined() ? this->m_rotation_matrix : this->get_rotation_matrix();
        return p_rgc.slice(0, start, end).reshape({-1, 3}).matmul(rotation).flatten();
    }

    ForceAndTangent Instance::_evaluate(const torch::Tensor &p_rgc, const bool p_tangent) const
    {
        const auto local = this->get_local_displacement(p_rgc);
        const auto offset = this->get_rgc_slice().first;
        std::vector<torch::Tensor> indices;
        std::vector<torch::Tensor> forces;
        std::vector<torch::Tensor> rows;
        std::vector<torch::Tensor> values;
        const auto part = this->get_shared_part();
        for (const auto &[name, block] : part->m_elements)
        {
            auto response =
                p_tangent ? block->get_force_and_tangent(local) : ForceAndTangent{block->get_force(local), {}, {}};
            auto &force = response.m_force;
            force.m_indices = force.m_indices + offset;
            force.m_values = force.m_values.reshape({-1, 3}).matmul(this->m_rotation_matrix.t()).flatten();
            if (p_tangent)
            {
                response.m_indices = response.m_indices + offset;
                auto &tangent = response.m_values;
                if (tangent.numel())
                {
                    tangent = torch::einsum("pi,nij,qj->npq", {this->m_rotation_matrix, tangent.reshape({-1, 3, 3}),
                                                               this->m_rotation_matrix})
                                  .flatten();
                }
            }
            // A single block already has the complete instance response in assembly coordinates.
            if (part->m_elements.size() == 1)
            {
                return response;
            }
            indices.push_back(std::move(force.m_indices));
            forces.push_back(std::move(force.m_values));
            if (p_tangent)
            {
                rows.push_back(std::move(response.m_indices));
                values.push_back(std::move(response.m_values));
            }
        }
        const auto empty = p_rgc.slice(0, 0, 0);
        return {{indices.empty() ? empty.to(torch::kLong) : torch::cat(indices),
                 forces.empty() ? empty : torch::cat(forces)},
                rows.empty() ? torch::empty({2, 0}, p_rgc.options().dtype(torch::kLong)) : torch::cat(rows, 1),
                values.empty() ? empty : torch::cat(values)};
    }

    void Instance::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected InstanceParameters.");
        this->m_parameters = std::make_shared<Parameters>(parameters->clone());
    }

    const Part &Instance::get_part() const
    {
        return *this->get_shared_part();
    }

    Instance::Instance(std::shared_ptr<const InstanceDefinition> p_definition)
        : m_definition(std::move(p_definition)),
          m_parameters(std::make_shared<Parameters>(this->m_definition->m_parameters.detached()))
    {
    }

    std::shared_ptr<Instance> Instance::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<Instance>(new Instance());
        copy->m_device = p_device;
        copy->m_rgc_slice = this->m_rgc_slice;
        copy->m_layout = this->m_layout;
        copy->m_definition = this->m_definition;
        copy->m_parameters = this->m_parameters;

        if (this->m_rotation_matrix.defined())
        {
            copy->m_rotation_matrix = this->m_rotation_matrix.to(p_device);
            copy->m_translation = this->m_translation.to(p_device);
        }
        return copy;
    }
} // namespace torchfea
