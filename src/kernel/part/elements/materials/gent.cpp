#include "part/elements/materials/gent.h"

#include "serialization/archive.h"

namespace torchfea
{
    void GentDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_parameters.m_mu);
        p_out.tensor(this->m_parameters.m_Jm);
        p_out.tensor(this->m_parameters.m_kappa);
    }

    std::shared_ptr<const MaterialDefinition> GentDefinition::deserialize(archive::Reader &p_in)
    {
        return std::make_shared<GentDefinition>(
            GentParameters{p_in.tensor(), p_in.tensor(), p_in.tensor()});
    }

    std::shared_ptr<MaterialsBase> GentDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<GentDefinition>(*this);
        }
        return std::shared_ptr<Gent>(new Gent(std::move(definition)));
    }

    GentRuntime::GentRuntime(const GentParameters &p_parameters, const torch::Device p_device)
        : InvariantHyperelasticRuntime(p_parameters.m_kappa, p_device, Volume::quadratic, false)
    {
        TORCH_CHECK(p_parameters.m_mu.is_floating_point() && p_parameters.m_Jm.is_floating_point(),
                    "Gent parameters must be floating tensors.");
        this->m_mu = p_parameters.m_mu.to(p_device).clone();
        this->m_Jm = p_parameters.m_Jm.to(p_device).clone();
    }

    InvariantHyperelasticRuntime::Derivatives GentRuntime::_derivatives(const torch::Tensor &p_I1,
                                                                        const torch::Tensor &) const
    {
        const auto mu = this->_field(this->m_mu, p_I1);
        const auto Jm = this->_field(this->m_Jm, p_I1);
        const auto remaining = 1. - (p_I1 - 3.) / Jm;
        return {-.5 * mu * Jm * remaining.log(), .5 * mu / remaining, .5 * mu / (Jm * remaining.square()), {}};
    }

    void Gent::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected GentParameters.");
        this->m_parameters = parameters->clone();
    }

    GentRuntime &Gent::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const GentRuntime &Gent::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const GentRuntime> Gent::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
}  // namespace torchfea
