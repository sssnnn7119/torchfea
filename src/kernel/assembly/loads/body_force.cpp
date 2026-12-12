#include "assembly/loads/body_force.h"

#include "assembly/assembly.h"
#include "part/elements/dimension3/element_3d.h"

namespace torchfea
{
    std::shared_ptr<BaseLoad> BodyForceDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<BodyForceDefinition>(*this);
        }
        return std::shared_ptr<BodyForce>(new BodyForce(std::move(definition)));
    }

    void BodyForceRuntime::set_required_DoFs(const AssemblyRuntime &p_runtime, torch::Tensor &p_mask) const
    {
        const auto &def = *this->m_load_def;
        const auto &instance = p_runtime.get_instance(def.m_instance_name);
        const auto [start, end] = instance.get_rgc_slice();
        auto local = p_mask.slice(0, start, end);
        instance.get_part_runtime()->m_elements_runtime.at(def.m_element_name)->set_required_DoFs(p_runtime, local);
    }

    void BodyForceRuntime::prepare_geometry(const AssemblyRuntime &p_runtime)
    {
        const auto parameters = std::move(this->m_parameters);
        const auto &instance = p_runtime.get_instance(this->m_load_def->m_instance_name);
        const auto &block = *instance.get_part_runtime()->m_elements_runtime.at(this->m_load_def->m_element_name);
        const auto &solid = dynamic_cast<const Element3DRuntime &>(block);
        TORCH_CHECK(solid.m_quadrature.m_shape.defined(), "Body force requires volume shape functions.");
        const auto offset = p_runtime.get_rgc_slice(this->m_load_def->m_instance_name).first;
        // Integrate reference volumes once and combine shared nodes before Newton iterations.
        const auto local = solid.m_indices.select(2, 0).flatten();
        const auto [first, inverse, counts] = torch::_unique2(local, true, true, false);
        const auto weights = solid.m_weights.matmul(solid.m_quadrature.m_shape).flatten();
        this->m_volume = weights.new_zeros({first.numel()}).index_add_(0, inverse, weights);
        const auto indices = (first.unsqueeze(1) + torch::arange(3, first.options())).flatten();
        this->m_reference = instance.get_nodes().flatten().index_select(0, indices);
        this->m_indices = indices + offset;
        if (parameters.m_force_density.defined())
        {
            this->set_work_condition(parameters);
        }
    }

    void BodyForceRuntime::set_work_condition(const LoadParameters &p_parameters)
    {
        const auto &values = dynamic_cast<const BodyForceParameters &>(p_parameters);
        this->m_parameter_values = this->_field(values.m_force_density, 3).clone();
    }

    std::shared_ptr<const LoadParameters> BodyForceRuntime::interpolate_parameters(const LoadParameters *p_start,
                                                                                   const LoadParameters &p_target,
                                                                                   const double p_alpha) const
    {
        const auto &target = dynamic_cast<const BodyForceParameters &>(p_target);
        const auto end = target.m_force_density.reshape({3});
        const auto start =
            p_start ? dynamic_cast<const BodyForceParameters &>(*p_start).m_force_density.to(end).reshape_as(end)
                    : torch::zeros_like(end);
        const auto current = torch::lerp(start, end, p_alpha);
        return std::make_shared<BodyForceParameters>(current);
    }

    torch::Tensor BodyForceRuntime::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto force = this->get_force(p_rgc);
        return force.m_values.dot(p_rgc.index_select(0, this->m_indices) + this->m_reference);
    }

    ForceContribution BodyForceRuntime::get_force(const torch::Tensor &) const
    {
        TORCH_CHECK(this->m_parameter_values.defined(), "Apply the load before assembly.");
        return {this->m_indices, (this->m_volume.unsqueeze(1) * this->m_parameter_values).flatten()};
    }

    ForceAndTangent BodyForceRuntime::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return {this->get_force(p_rgc), this->m_indices.new_empty({2, 0}), p_rgc.new_empty({0})};
    }

    void BodyForce::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected BodyForceParameters.");
        this->m_parameters = parameters->clone();
    }

    BodyForceRuntime &BodyForce::get_runtime(torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const BodyForceRuntime &BodyForce::get_runtime(torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const BodyForceRuntime> BodyForce::get_shared_runtime(torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
} // namespace torchfea
