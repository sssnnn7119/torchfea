#include "assembly/loads/spherical_joint.h"

#include "assembly/assembly.h"

namespace torchfea
{
    std::shared_ptr<BaseLoad> SphericalJointDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<SphericalJointDefinition>(*this);
        }
        return std::shared_ptr<SphericalJoint>(new SphericalJoint(std::move(definition)));
    }

    void SphericalJointRuntime::prepare_geometry(const AssemblyRuntime &p_runtime)
    {
        const auto parameters = std::move(this->m_parameters);
        this->PenaltyJointRuntime::prepare_geometry(p_runtime);
        if (parameters.m_k.defined())
        {
            this->set_work_condition(parameters);
        }
    }

    void SphericalJointRuntime::set_work_condition(const LoadParameters &p_parameters)
    {
        const auto &values = dynamic_cast<const SphericalJointParameters &>(p_parameters);
        TORCH_CHECK(values.m_k.numel() == 1 && values.m_k.isfinite().all().item<bool>() &&
                        values.m_k.item<double>() > 0. && values.m_connection_point.isfinite().all().item<bool>(),
                    "Expected positive joint stiffness and a finite connection point.");
        this->m_parameter_values =
            torch::cat({this->_field(values.m_k, 1), this->_field(values.m_connection_point, 3)});
    }

    std::shared_ptr<const LoadParameters> SphericalJointRuntime::interpolate_parameters(
        const LoadParameters *, const LoadParameters &p_target, const double) const
    {
        const auto &target = dynamic_cast<const SphericalJointParameters &>(p_target);
        // Passive interactions are fully active throughout each step, as in Python BaseLoad.
        return std::make_shared<SphericalJointParameters>(target);
    }

    torch::Tensor SphericalJointRuntime::_projector() const
    {
        return torch::eye(3, 6, this->m_parameter_values.options());
    }

    void SphericalJoint::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected SphericalJointParameters.");
        this->m_parameters = parameters->clone();
    }

    SphericalJointRuntime &SphericalJoint::get_runtime(torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const SphericalJointRuntime &SphericalJoint::get_runtime(torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const SphericalJointRuntime> SphericalJoint::get_shared_runtime(torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
} // namespace torchfea
