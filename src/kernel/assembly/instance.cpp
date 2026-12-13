#include "assembly/instance.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"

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

    InstanceRuntime::InstanceRuntime(std::weak_ptr<const PartRuntime> p_part_runtime,
                                     const InstanceParameters &p_parameters)
        : m_part_runtime(std::move(p_part_runtime)), m_parameters(p_parameters.clone())
    {
        this->m_device = this->get_part_runtime()->get_device();
    }

    void InstanceRuntime::initialize()
    {
        const auto placement = std::move(this->m_parameters);
        const auto part = this->get_part_runtime();
        const auto &nodes = part->m_nodes;
        auto rotation = torch::eye(3, nodes.options());
        auto translation = torch::zeros({3}, nodes.options());
        if (placement.m_rotation.defined())
        {
            const auto &vector = placement.m_rotation;
            const auto v = vector.to(nodes);
            TORCH_CHECK(v.numel() == 3 && v.dim() == 1 && vector.is_floating_point(),
                        "Expected a floating rotation vector [3].");
            const auto zero = torch::zeros_like(v[0]);
            const auto skew =
                torch::stack({zero, -v[2], v[1], v[2], zero, -v[0], -v[1], v[0], zero}).reshape({3, 3});
            rotation = torch::linalg_matrix_exp(skew);
        }
        if (placement.m_translation.defined())
        {
            TORCH_CHECK(placement.m_translation.sizes() == at::IntArrayRef{3} &&
                            placement.m_translation.is_floating_point(),
                        "Expected floating translation [3].");
            translation = placement.m_translation.to(nodes);
        }
        this->m_rotation_matrix = rotation;
        this->m_translation = translation;
    }

    uint64_t InstanceRuntime::get_num_rgc_dofs() const
    {
        return static_cast<uint64_t>(this->get_part_runtime()->m_nodes.numel());
    }

    void InstanceRuntime::set_required_DoFs(torch::Tensor &p_mask) const
    {
        const auto [start, end] = this->get_rgc_slice();
        auto local = p_mask.slice(0, start, end);
        const auto part = this->get_part_runtime();
        for (const auto &[name, element] : part->m_elements_runtime)
        {
            element->set_required_DoFs(local);
        }
    }

    void InstanceRuntime::set_surface_dofs(const std::string &p_name, torch::Tensor &p_mask) const
    {
        const auto [start, end] = this->get_rgc_slice();
        auto local = p_mask.slice(0, start, end);
        this->get_part_runtime()->set_surface_dofs(p_name, local);
    }

    std::shared_ptr<const PartRuntime> InstanceRuntime::get_part_runtime() const
    {
        const auto part = this->m_part_runtime.lock();
        TORCH_CHECK(part, "The instance part runtime is unbound or has expired.");
        return part;
    }

    torch::Tensor InstanceRuntime::get_nodes() const
    {
        const at::AutoGradMode guard(true);
        return this->get_part_runtime()->m_nodes.matmul(this->m_rotation_matrix.t()) +
               this->m_translation;
    }

    torch::Tensor InstanceRuntime::get_rotation_matrix() const
    {
        const at::AutoGradMode guard(true);
        return this->m_rotation_matrix.clone();
    }

    torch::Tensor InstanceRuntime::get_translation() const
    {
        const at::AutoGradMode guard(true);
        return this->m_translation.clone();
    }

    torch::Tensor InstanceRuntime::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto local = this->_local_coordinates(p_rgc);
        auto energy = torch::zeros({}, p_rgc.options());
        const auto part = this->get_part_runtime();
        for (const auto &[name, block] : part->m_elements_runtime)
        {
            energy = energy + block->get_potential_energy(local);
        }
        return energy;
    }

    ForceContribution InstanceRuntime::get_force(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, false).m_force;
    }

    ForceAndTangent InstanceRuntime::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, true);
    }

    torch::Tensor InstanceRuntime::_local_coordinates(const torch::Tensor &p_rgc) const
    {
        const auto [start, end] = this->get_rgc_slice();
        return p_rgc.slice(0, start, end)
            .reshape({-1, 3})
            .matmul(this->m_rotation_matrix)
            .flatten();
    }

    ForceAndTangent InstanceRuntime::_evaluate(const torch::Tensor &p_rgc, const bool p_tangent) const
    {
        const auto local = this->_local_coordinates(p_rgc);
        std::vector<torch::Tensor> indices;
        std::vector<torch::Tensor> forces;
        std::vector<torch::Tensor> rows;
        std::vector<torch::Tensor> values;
        const auto part = this->get_part_runtime();
        for (const auto &[name, block] : part->m_elements_runtime)
        {
            const auto response = p_tangent ? block->get_force_and_tangent(local)
                                            : ForceAndTangent{block->get_force(local), {}, {}};
            indices.push_back(response.m_force.m_indices + this->get_rgc_slice().first);
            forces.push_back(
                response.m_force.m_values.reshape({-1, 3}).matmul(this->m_rotation_matrix.t()).flatten());
            if (p_tangent)
            {
                auto tangent = response.m_values;
                if (tangent.numel())
                {
                    tangent = torch::einsum("pi,nij,qj->npq",
                                            {this->m_rotation_matrix, tangent.reshape({-1, 3, 3}),
                                             this->m_rotation_matrix})
                                  .flatten();
                }
                rows.push_back(response.m_indices + this->get_rgc_slice().first);
                values.push_back(tangent);
            }
        }
        const auto empty = p_rgc.slice(0, 0, 0);
        return {{indices.empty() ? empty.to(torch::kLong) : torch::cat(indices),
                 forces.empty() ? empty : torch::cat(forces)},
                rows.empty() ? torch::empty({2, 0}, p_rgc.options().dtype(torch::kLong))
                             : torch::cat(rows, 1),
                values.empty() ? empty : torch::cat(values)};
    }

    void Instance::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected InstanceParameters.");
        this->m_parameters = parameters->clone();
    }

    InstanceRuntime &Instance::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const InstanceRuntime &Instance::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const InstanceRuntime> Instance::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

    const Part &Instance::get_part() const
    {
        const auto assembly = this->get_parent().lock();
        TORCH_CHECK(assembly, "Instance requires its owning assembly to look up its source part.");
        return assembly->get_part(this->get_definition().m_part_name);
    }

    std::shared_ptr<InstanceRuntime> Instance::create_runtime(std::weak_ptr<const PartRuntime> p_part_runtime)
    {
        const auto runtime = std::shared_ptr<Runtime>(new Runtime(std::move(p_part_runtime), this->m_parameters));
        this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
        return runtime;
    }

    Instance::Instance(std::shared_ptr<const InstanceDefinition> p_definition)
        : m_definiition(std::move(p_definition)),
          m_parameters(this->m_definiition->m_parameters.detached())
    {
    }
} // namespace torchfea
