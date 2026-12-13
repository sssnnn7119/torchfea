#include "part/elements/materials/neo_hookean_lnj.h"

#include "serialization/archive.h"

namespace torchfea
{
    void NeoHookeanLnJDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_parameters.m_mu);
        p_out.tensor(this->m_parameters.m_kappa);
    }

    std::shared_ptr<const MaterialDefinition> NeoHookeanLnJDefinition::deserialize(archive::Reader &p_in)
    {
        return std::make_shared<NeoHookeanLnJDefinition>(
            NeoHookeanLnJParameters{p_in.tensor(), p_in.tensor()});
    }

    std::shared_ptr<MaterialsBase> NeoHookeanLnJDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<NeoHookeanLnJDefinition>(*this);
        }
        return std::shared_ptr<NeoHookeanLnJ>(new NeoHookeanLnJ(std::move(definition)));
    }

    NeoHookeanLnJRuntime::NeoHookeanLnJRuntime(const NeoHookeanLnJParameters &p_parameters,
                                               const torch::Device p_device)
        : InvariantHyperelasticRuntime(p_parameters.m_kappa, p_device, Volume::logarithmic, false)
    {
        TORCH_CHECK(p_parameters.m_mu.is_floating_point(),
                    "NeoHookeanLnJ parameters must be floating tensors.");
        this->m_mu = p_parameters.m_mu.to(p_device).clone();
    }

    InvariantHyperelasticRuntime::Derivatives NeoHookeanLnJRuntime::_derivatives(const torch::Tensor &p_I1,
                                                                                 const torch::Tensor &) const
    {
        const auto mu = this->_field(this->m_mu, p_I1);
        return {.5 * mu * (p_I1 - 3.), .5 * mu, {}, {}};
    }

    void NeoHookeanLnJ::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected NeoHookeanLnJParameters.");
        this->m_parameters = parameters->clone();
    }

    NeoHookeanLnJRuntime &NeoHookeanLnJ::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const NeoHookeanLnJRuntime &NeoHookeanLnJ::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const NeoHookeanLnJRuntime> NeoHookeanLnJ::get_shared_runtime(
        const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
}  // namespace torchfea
