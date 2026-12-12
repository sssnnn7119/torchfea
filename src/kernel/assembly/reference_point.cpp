#include "assembly/reference_point.h"

namespace torchfea
{

    std::shared_ptr<ReferencePoint> ReferencePointDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<ReferencePointDefinition>(*this);
        }
        return std::shared_ptr<ReferencePoint>(new ReferencePoint(std::move(definition)));
    }

    void ReferencePointRuntime::prepare_geometry()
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

    ReferencePointRuntime &ReferencePoint::get_runtime(torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const ReferencePointRuntime &ReferencePoint::get_runtime(torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const ReferencePointRuntime> ReferencePoint::get_shared_runtime(torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const ReferencePointRuntime> ReferencePoint::build_runtimes(const torch::Device p_device)
    {
        const auto runtime = this->create_runtime(p_device);
        runtime->prepare_geometry();
        return runtime;
    }
}  // namespace torchfea
