#include "assembly/loads/spherical_joint.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"

namespace torchfea
{
    void SphericalJointParameters::serialize(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_k);
        p_out.tensor(this->m_connection_point);
    }

    std::shared_ptr<const LoadParameters> SphericalJointParameters::deserialize(archive::Reader &p_in)
    {
        const auto k = p_in.tensor();
        const auto connection_point = p_in.tensor();
        return std::make_shared<SphericalJointParameters>(k, connection_point);
    }

    void SphericalJointDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.text(this->m_rp_name1);
        p_out.text(this->m_rp_name2);
    }

    std::shared_ptr<const LoadDefinition> SphericalJointDefinition::deserialize(archive::Reader &p_in)
    {
        const auto rp_name1 = p_in.text();
        const auto rp_name2 = p_in.text();
        return std::make_shared<SphericalJointDefinition>(rp_name1, rp_name2);
    }

    std::shared_ptr<BaseLoad> SphericalJointDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<SphericalJointDefinition>(*this);
        }
        return std::shared_ptr<SphericalJoint>(new SphericalJoint(std::move(definition)));
    }

    void SphericalJointRuntime::initialize()
    {
        const auto parameters = std::move(this->m_parameters);
        this->PenaltyJointRuntime::initialize();
        if (parameters.m_k.defined())
        {
            this->set_work_condition(parameters);
        }
    }

    void SphericalJointRuntime::set_work_condition(const LoadParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const SphericalJointParameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected SphericalJointParameters.");
        TORCH_CHECK(parameters->m_k.numel() == 1 && parameters->m_k.isfinite().all().item<bool>() &&
                        parameters->m_k.item<double>() > 0. && parameters->m_connection_point.isfinite().all().item<bool>(),
                    "Expected positive joint stiffness and a finite connection point.");
        this->m_parameter_values =
            torch::cat({this->_field(parameters->m_k, 1), this->_field(parameters->m_connection_point, 3)});
    }

    std::shared_ptr<const LoadParameters> SphericalJointRuntime::interpolate_parameters(
        const LoadParameters *, const LoadParameters &p_target, const double) const
    {
        const auto *target = dynamic_cast<const SphericalJointParameters *>(&p_target);
        TORCH_CHECK(target, "Expected SphericalJointParameters.");
        // Passive interactions are fully active throughout each step, as in Python BaseLoad.
        return std::make_shared<SphericalJointParameters>(*target);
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

    SphericalJointRuntime &SphericalJoint::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const SphericalJointRuntime &SphericalJoint::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const SphericalJointRuntime> SphericalJoint::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
} // namespace torchfea
