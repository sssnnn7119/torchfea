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

    void ReferencePoint::prepare()
    {
        const auto &node = this->m_parameters->m_node;
        TORCH_CHECK(node.defined() && node.is_floating_point() && node.sizes() == at::IntArrayRef{3},
                    "Reference point requires a floating position [3].");
        this->m_node = node.to(torch::kDouble).clone();
    }

    torch::Tensor ReferencePoint::get_node() const
    {
        const at::AutoGradMode guard(true);
        return this->m_node.defined() ? this->m_node.clone() : this->m_parameters->m_node.to(torch::kDouble).clone();
    }

    torch::Tensor ReferencePoint::get_translation_indices() const
    {
        const auto start = this->get_rgc_slice().first;
        return torch::arange(start, start + 3, torch::TensorOptions().device(this->m_device).dtype(torch::kLong));
    }

    void ReferencePoint::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected ReferencePointParameters.");
        this->m_parameters = std::make_shared<Parameters>(parameters->clone());
    }

    std::shared_ptr<ReferencePoint> ReferencePoint::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<ReferencePoint>(new ReferencePoint());
        copy->m_device = p_device;
        copy->m_rgc_slice = this->m_rgc_slice;
        copy->m_definition = this->m_definition;
        copy->m_parameters = this->m_parameters;
        if (this->m_node.defined())
        {
            copy->m_node = this->m_node.to(p_device);
        }

        return copy;
    }
} // namespace torchfea
