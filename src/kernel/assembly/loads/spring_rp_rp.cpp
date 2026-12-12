#include "assembly/loads/spring_rp_rp.h"

#include "assembly/assembly.h"

namespace torchfea
{
    std::shared_ptr<BaseLoad> SpringRpRpDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<SpringRpRpDefinition>(*this);
        }
        return std::shared_ptr<SpringRpRp>(new SpringRpRp(std::move(definition)));
    }

    void SpringRpRpRuntime::set_required_DoFs(const AssemblyRuntime &p_runtime, torch::Tensor &p_mask) const
    {
        const auto &def = *this->m_load_def;
        for (const auto *name : {&def.m_rp_name1, &def.m_rp_name2})
        {
            const auto [start, end] = p_runtime.get_reference_point(*name).get_rgc_slice();
            p_mask.slice(0, start, end - 3).fill_(true);
        }
    }

    void SpringRpRpRuntime::prepare_geometry(const AssemblyRuntime &p_runtime)
    {
        const auto parameters = std::move(this->m_parameters);
        const auto &name = this->m_load_def->m_rp_name1;
        this->m_reference = p_runtime.get_reference_point(name).get_node();
        const auto xyz = torch::arange(3, torch::TensorOptions().device(this->m_device).dtype(torch::kLong));
        this->m_indices = xyz + p_runtime.get_rgc_slice(name).first;
        const auto &second = this->m_load_def->m_rp_name2;
        this->m_reference = p_runtime.get_reference_point(second).get_node() - this->m_reference;
        this->m_indices = torch::cat({this->m_indices, xyz + p_runtime.get_rgc_slice(second).first});
        const auto size = this->m_indices.numel();
        this->m_tangent_indices =
            torch::stack({this->m_indices.repeat_interleave(size), this->m_indices.repeat({size})});
        if (parameters.m_k.defined())
        {
            this->set_work_condition(parameters);
        }
    }

    void SpringRpRpRuntime::set_work_condition(const LoadParameters &p_parameters)
    {
        const auto &values = dynamic_cast<const SpringRpRpParameters &>(p_parameters);
        const auto initial = this->m_reference.norm().reshape({1});
        auto length = initial;
        if (values.m_rest_length.defined())
        {
            const auto supplied = this->_field(values.m_rest_length, 1);
            length = torch::where(supplied < 0., initial, supplied);
        }
        this->m_parameter_values = torch::cat({this->_field(values.m_k, 1), length});
    }

    std::shared_ptr<const LoadParameters> SpringRpRpRuntime::interpolate_parameters(const LoadParameters *,
                                                                                    const LoadParameters &p_target,
                                                                                    const double) const
    {
        const auto &target = dynamic_cast<const SpringRpRpParameters &>(p_target);
        // Passive interactions are fully active throughout each step, as in Python BaseLoad.
        return std::make_shared<SpringRpRpParameters>(target);
    }

    torch::Tensor SpringRpRpRuntime::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto &values = this->m_parameter_values;
        return -.5 * values[0] * (this->_separation(p_rgc).norm() - values[-1]).square();
    }

    ForceContribution SpringRpRpRuntime::get_force(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, false).m_force;
    }

    ForceAndTangent SpringRpRpRuntime::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, true);
    }

    torch::Tensor SpringRpRpRuntime::_separation(const torch::Tensor &p_rgc) const
    {
        const auto u = p_rgc.index_select(0, this->m_indices);
        return this->m_reference + u.slice(0, 3) - u.slice(0, 0, 3);
    }

    ForceAndTangent SpringRpRpRuntime::_evaluate(const torch::Tensor &p_rgc, const bool p_tangent) const
    {
        const auto &values = this->m_parameter_values;
        const auto d = this->_separation(p_rgc);
        const auto length = d.norm();
        if (length.item<double>() < 1e-16)
        {
            return {{this->m_indices, p_rgc.new_zeros({this->m_indices.numel()}) + values.sum() * 0.},
                    this->m_indices.new_empty({2, 0}),
                    p_rgc.new_empty({0})};
        }
        const auto n = d / length;
        const auto extension = length - values[-1];
        const auto f = values[0] * extension * n;
        const ForceContribution force{this->m_indices, torch::cat({f, -f})};
        if (!p_tangent)
        {
            return {force, {}, {}};
        }
        const auto nn = torch::outer(n, n);
        const auto k = values[0] * (nn + extension / length * (torch::eye(3, p_rgc.options()) - nn));
        return {force, this->m_tangent_indices,
                torch::cat({torch::cat({-k, k}, 1), torch::cat({k, -k}, 1)}).flatten()};
    }

    void SpringRpRp::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected SpringRpRpParameters.");
        this->m_parameters = parameters->clone();
    }

    SpringRpRpRuntime &SpringRpRp::get_runtime(torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const SpringRpRpRuntime &SpringRpRp::get_runtime(torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const SpringRpRpRuntime> SpringRpRp::get_shared_runtime(torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
} // namespace torchfea
