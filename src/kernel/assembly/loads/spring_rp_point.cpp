#include "assembly/loads/spring_rp_point.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"

namespace torchfea
{
    void SpringRpPointParameters::serialize(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_k);
        p_out.tensor(this->m_point);
        p_out.tensor(this->m_rest_length);
    }

    std::shared_ptr<const LoadParameters> SpringRpPointParameters::deserialize(archive::Reader &p_in)
    {
        const auto k = p_in.tensor();
        const auto point = p_in.tensor();
        const auto rest_length = p_in.tensor();
        return std::make_shared<SpringRpPointParameters>(k, point, rest_length);
    }

    void SpringRpPointDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.text(this->m_rp_name);
    }

    std::shared_ptr<const LoadDefinition> SpringRpPointDefinition::deserialize(archive::Reader &p_in)
    {
        const auto rp_name = p_in.text();
        return std::make_shared<SpringRpPointDefinition>(rp_name);
    }

    std::shared_ptr<BaseLoad> SpringRpPointDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<SpringRpPointDefinition>(*this);
        }
        return std::shared_ptr<SpringRpPoint>(new SpringRpPoint(std::move(definition)));
    }

    void SpringRpPointRuntime::set_required_DoFs(torch::Tensor &p_mask) const
    {
        const auto assembly = this->get_assembly_runtime();
        const auto &def = *this->m_load_def;
        const auto [start, end] = assembly->get_reference_point(def.m_rp_name).get_rgc_slice();
        p_mask.slice(0, start, end - 3).fill_(true);
    }

    void SpringRpPointRuntime::initialize()
    {
        const auto assembly = this->get_assembly_runtime();
        const auto parameters = std::move(this->m_parameters);
        const auto &point = assembly->get_reference_point(this->m_load_def->m_rp_name);
        this->m_reference = point.get_node();
        const auto xyz = torch::arange(3, torch::TensorOptions().device(this->m_device).dtype(torch::kLong));
        this->m_force_indices = xyz + point.get_rgc_slice().first;
        const auto size = this->m_force_indices.numel();
        this->m_tangent_indices =
            torch::stack({this->m_force_indices.repeat_interleave(size), this->m_force_indices.repeat({size})});
        if (parameters.m_k.defined())
        {
            this->set_work_condition(parameters);
        }
    }

    void SpringRpPointRuntime::set_work_condition(const LoadParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const SpringRpPointParameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected SpringRpPointParameters.");
        const auto point = this->_field(parameters->m_point, 3);
        const auto length = parameters->m_rest_length.defined() ? this->_field(parameters->m_rest_length, 1)
                                                           : (point - this->m_reference).norm().reshape({1});
        this->m_parameter_values = torch::cat({this->_field(parameters->m_k, 1), point, length});
    }

    std::shared_ptr<const LoadParameters> SpringRpPointRuntime::interpolate_parameters(
        const LoadParameters *, const LoadParameters &p_target, const double) const
    {
        const auto *target = dynamic_cast<const SpringRpPointParameters *>(&p_target);
        TORCH_CHECK(target, "Expected SpringRpPointParameters.");
        // Passive interactions are fully active throughout each step, as in Python BaseLoad.
        return std::make_shared<SpringRpPointParameters>(*target);
    }

    torch::Tensor SpringRpPointRuntime::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto &values = this->m_parameter_values;
        return -.5 * values[0] * (this->_separation(p_rgc).norm() - values[-1]).square();
    }

    ForceContribution SpringRpPointRuntime::get_force(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, false).m_force;
    }

    ForceAndTangent SpringRpPointRuntime::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, true);
    }

    torch::Tensor SpringRpPointRuntime::_separation(const torch::Tensor &p_rgc) const
    {
        const auto u = p_rgc.index_select(0, this->m_force_indices);
        return this->m_parameter_values.slice(0, 1, 4) - this->m_reference - u;
    }

    ForceAndTangent SpringRpPointRuntime::_evaluate(const torch::Tensor &p_rgc, const bool p_tangent) const
    {
        const auto &values = this->m_parameter_values;
        const auto d = this->_separation(p_rgc);
        const auto length = d.norm();
        if (length.item<double>() < 1e-16)
        {
            return {{this->m_force_indices, p_rgc.new_zeros({this->m_force_indices.numel()}) + values.sum() * 0.},
                    this->m_force_indices.new_empty({2, 0}),
                    p_rgc.new_empty({0})};
        }
        const auto n = d / length;
        const auto extension = length - values[-1];
        const auto f = values[0] * extension * n;
        const ForceContribution force{this->m_force_indices, f};
        if (!p_tangent)
        {
            return {force, {}, {}};
        }
        const auto nn = torch::outer(n, n);
        const auto k = values[0] * (nn + extension / length * (torch::eye(3, p_rgc.options()) - nn));
        return {force, this->m_tangent_indices, -k.flatten()};
    }

    void SpringRpPoint::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected SpringRpPointParameters.");
        this->m_parameters = parameters->clone();
    }

    SpringRpPointRuntime &SpringRpPoint::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const SpringRpPointRuntime &SpringRpPoint::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const SpringRpPointRuntime> SpringRpPoint::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
} // namespace torchfea
