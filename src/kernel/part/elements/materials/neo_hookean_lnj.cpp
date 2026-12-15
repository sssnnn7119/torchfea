#include "part/elements/materials/neo_hookean_lnj.h"

#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        const bool registered =
            MaterialDefinition::register_type<NeoHookeanLnJDefinition>(); ///< Registers the NeoHookeanLnJ definition.
    } // namespace

    void NeoHookeanLnJDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_parameters.m_mu);
        p_out.tensor(this->m_parameters.m_kappa);
    }

    std::shared_ptr<const MaterialDefinition> NeoHookeanLnJDefinition::read_fields(archive::Reader &p_in)
    {
        return std::make_shared<NeoHookeanLnJDefinition>(NeoHookeanLnJParameters{p_in.tensor(), p_in.tensor()});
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

    void NeoHookeanLnJ::prepare()
    {
        const auto &parameters = *this->m_parameters;
        this->m_kappa = parameters.m_kappa;
        TORCH_CHECK(this->m_kappa.is_floating_point(), "Bulk modulus must be floating point.");
        this->m_volume_type = Volume::logarithmic;

        TORCH_CHECK(parameters.m_mu.is_floating_point(), "NeoHookeanLnJ parameters must be floating tensors.");
        this->m_mu = parameters.m_mu;
    }

    InvariantHyperelastic::Derivatives NeoHookeanLnJ::_derivatives(const torch::Tensor &p_I1,
                                                                   const torch::Tensor &) const
    {
        const auto mu = MaterialsBase::_field(this->m_mu, p_I1);
        return {.5 * mu * (p_I1 - 3.), .5 * mu, {}, {}};
    }

    void NeoHookeanLnJ::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected NeoHookeanLnJParameters.");
        this->m_parameters = std::make_shared<Parameters>(*parameters);
    }

    std::shared_ptr<MaterialsBase> NeoHookeanLnJ::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<NeoHookeanLnJ>(new NeoHookeanLnJ());
        copy->m_device = p_device;
        copy->m_definition = this->m_definition;
        copy->m_parameters = this->m_parameters;
        copy->m_volume_type = this->m_volume_type;

        if (this->m_kappa.defined())
        {
            copy->m_kappa = this->m_kappa.to(p_device);
            copy->m_mu = this->m_mu.to(p_device);
        }
        return copy;
    }
} // namespace torchfea
