#include "assembly/loads/spherical_joint.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        const bool registered = LoadDefinition::register_type<SphericalJointDefinition>();
    } // namespace

    void SphericalJointDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.text(this->m_rp_name1);
        p_out.text(this->m_rp_name2);
    }

    std::shared_ptr<const LoadDefinition> SphericalJointDefinition::read_fields(archive::Reader &p_in)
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

    std::shared_ptr<LoadParameters> SphericalJoint::interpolate_parameters(const LoadParameters *,
                                                                           const LoadParameters &p_target,
                                                                           const double) const
    {
        const auto *target = dynamic_cast<const SphericalJointParameters *>(&p_target);
        TORCH_CHECK(target && target->m_values.defined(), "Expected SphericalJointParameters.");
        const auto &values = target->m_values;
        TORCH_CHECK(values.isfinite().all().item<bool>() && values[0].item<double>() > 0.,
                    "Expected positive joint stiffness and a finite connection point.");
        return std::make_shared<SphericalJointParameters>(*target);
    }

    torch::Tensor SphericalJoint::_projector() const
    {
        return torch::eye(3, 6, this->_get_values().options());
    }

    std::shared_ptr<BaseLoad> SphericalJoint::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<SphericalJoint>(new SphericalJoint(this->m_definition));
        copy->m_device = p_device;
        copy->m_rgc_slice = this->m_rgc_slice;

        if (this->m_node1.defined())
        {
            copy->m_node1 = this->m_node1.to(p_device);
            copy->m_node2 = this->m_node2.to(p_device);
            copy->m_force_indices = this->m_force_indices.to(p_device);
            copy->m_tangent_indices = this->m_tangent_indices.to(p_device);
        }
        return copy;
    }
} // namespace torchfea
