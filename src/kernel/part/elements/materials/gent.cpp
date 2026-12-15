#include "part/elements/materials/gent.h"

#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        const bool registered = MaterialDefinition::register_type<GentDefinition>(); ///< Registers the Gent definition.
    } // namespace

    void GentDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_parameters.m_mu);
        p_out.tensor(this->m_parameters.m_Jm);
        p_out.tensor(this->m_parameters.m_kappa);
    }

    std::shared_ptr<const MaterialDefinition> GentDefinition::read_fields(archive::Reader &p_in)
    {
        return std::make_shared<GentDefinition>(GentParameters{p_in.tensor(), p_in.tensor(), p_in.tensor()});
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

    void Gent::prepare()
    {
        const auto &parameters = *this->m_parameters;
        this->m_kappa = parameters.m_kappa;
        TORCH_CHECK(this->m_kappa.is_floating_point(), "Bulk modulus must be floating point.");

        TORCH_CHECK(parameters.m_mu.is_floating_point() && parameters.m_Jm.is_floating_point(),
                    "Gent parameters must be floating tensors.");
        this->m_mu = parameters.m_mu;
        this->m_Jm = parameters.m_Jm;
    }

    InvariantHyperelastic::Derivatives Gent::_derivatives(const torch::Tensor &p_I1, const torch::Tensor &) const
    {
        const auto mu = MaterialsBase::_field(this->m_mu, p_I1);
        const auto Jm = MaterialsBase::_field(this->m_Jm, p_I1);
        const auto remaining = 1. - (p_I1 - 3.) / Jm;
        return {-.5 * mu * Jm * remaining.log(), .5 * mu / remaining, .5 * mu / (Jm * remaining.square()), {}};
    }

    void Gent::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected GentParameters.");
        this->m_parameters = std::make_shared<Parameters>(*parameters);
    }

    std::shared_ptr<MaterialsBase> Gent::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<Gent>(new Gent());
        copy->m_device = p_device;
        copy->m_definition = this->m_definition;
        copy->m_parameters = this->m_parameters;

        if (this->m_kappa.defined())
        {
            copy->m_kappa = this->m_kappa.to(p_device);
            copy->m_mu = this->m_mu.to(p_device);
            copy->m_Jm = this->m_Jm.to(p_device);
        }
        return copy;
    }
} // namespace torchfea
