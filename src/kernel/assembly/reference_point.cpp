#include "assembly/reference_point.h"

#include "serialization/archive.h"

namespace torchfea
{

    void ReferencePointDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_parameters.m_node);
    }

    std::shared_ptr<const ReferencePointDefinition> ReferencePointDefinition::deserialize(archive::Reader &p_in)
    {
        return std::make_shared<ReferencePointDefinition>(ReferencePointParameters(p_in.tensor()));
    }

    std::shared_ptr<ReferencePoint> ReferencePointDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<ReferencePointDefinition>(*this);
        }
        return std::shared_ptr<ReferencePoint>(new ReferencePoint(std::move(definition)));
    }

    void ReferencePointRuntime::initialize()
    {
        const auto node = std::move(this->m_parameters.m_node);
        TORCH_CHECK(node.defined() && node.is_floating_point() && node.sizes() == at::IntArrayRef{3},
                    "Reference point requires a floating position [3].");
        this->m_node = node.to(this->m_device, torch::kDouble);
    }

    torch::Tensor ReferencePointRuntime::get_node() const
    {
        const at::AutoGradMode guard(true);
        TORCH_CHECK(this->m_node.defined(), "The reference point has no prepared position.");
        return this->m_node.clone();
    }

    void ReferencePoint::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected ReferencePointParameters.");
        this->m_parameters = parameters->clone();
    }

    ReferencePointRuntime &ReferencePoint::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const ReferencePointRuntime &ReferencePoint::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const ReferencePointRuntime> ReferencePoint::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
}  // namespace torchfea
