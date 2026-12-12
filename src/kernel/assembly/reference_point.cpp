#include "assembly/reference_point.h"

#include "assembly/assembly.h"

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

    ReferencePointRuntime::ReferencePointRuntime(const ReferencePointDefinition &, const ReferencePointParameters &p_parameters,
                                       const AssemblyRuntime &p_runtime)
    {
        const auto &node = p_parameters.m_node;
        TORCH_CHECK(node.defined() && node.is_floating_point() && node.sizes() == at::IntArrayRef{3},
                    "Reference point requires a floating position [3].");
        this->m_node = node.to(p_runtime.get_device(), torch::kDouble).clone();
        this->m_device = this->m_node.device();
    }

    torch::Tensor ReferencePointRuntime::get_node() const
    {
        const at::AutoGradMode guard(true);
        TORCH_CHECK(this->m_node.defined(), "The reference point has no prepared position.");
        return this->m_node.clone();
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

    void ReferencePoint::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected ReferencePointParameters.");
        this->set_parameters(*parameters);
    }
}  // namespace torchfea
