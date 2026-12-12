#include "assembly/loads/single_dof_joint.h"

#include "assembly/assembly.h"

namespace torchfea
{
    std::shared_ptr<BaseLoad> SingleDoFJointDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<SingleDoFJointDefinition>(*this);
        }
        return std::shared_ptr<SingleDoFJoint>(new SingleDoFJoint(std::move(definition)));
    }

    void SingleDoFJointRuntime::initialize()
    {
        const auto parameters = std::move(this->m_parameters);
        this->PenaltyJointRuntime::initialize();
        if (parameters.m_k.defined())
        {
            this->set_work_condition(parameters);
        }
    }

    void SingleDoFJointRuntime::set_work_condition(const LoadParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const SingleDoFJointParameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected SingleDoFJointParameters.");
        TORCH_CHECK(parameters->m_k.numel() == 1 && parameters->m_k.isfinite().all().item<bool>() &&
                        parameters->m_k.item<double>() > 0. && parameters->m_connection_point.isfinite().all().item<bool>(),
                    "Expected positive joint stiffness and a finite connection point.");
        TORCH_CHECK(parameters->m_free_direction.isfinite().all().item<bool>() &&
                        parameters->m_free_direction.norm().item<double>() > 0.,
                    "Expected a finite, nonzero joint direction.");
        this->m_parameter_values =
            torch::cat({this->_field(parameters->m_k, 1), this->_field(parameters->m_connection_point, 3),
                        this->_field(parameters->m_free_direction, 6)});
    }

    std::shared_ptr<const LoadParameters> SingleDoFJointRuntime::interpolate_parameters(
        const LoadParameters *, const LoadParameters &p_target, const double) const
    {
        const auto *target = dynamic_cast<const SingleDoFJointParameters *>(&p_target);
        TORCH_CHECK(target, "Expected SingleDoFJointParameters.");
        // Passive interactions are fully active throughout each step, as in Python BaseLoad.
        return std::make_shared<SingleDoFJointParameters>(*target);
    }

    torch::Tensor SingleDoFJointRuntime::_projector() const
    {
        const auto direction = this->m_parameter_values.slice(0, 4);
        return torch::eye(6, direction.options()) - torch::outer(direction, direction) / direction.dot(direction);
    }

    void SingleDoFJoint::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected SingleDoFJointParameters.");
        this->m_parameters = parameters->clone();
    }

    SingleDoFJointRuntime &SingleDoFJoint::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const SingleDoFJointRuntime &SingleDoFJoint::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const SingleDoFJointRuntime> SingleDoFJoint::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
} // namespace torchfea
