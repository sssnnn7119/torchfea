#include "part/elements/materials/arruda_boyce.h"

#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        const bool registered =
            MaterialDefinition::register_type<ArrudaBoyceDefinition>(); ///< Registers the ArrudaBoyce definition.
    } // namespace

    void ArrudaBoyceDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_parameters.m_mu);
        p_out.tensor(this->m_parameters.m_N);
        p_out.tensor(this->m_parameters.m_kappa);
        p_out.integer(this->m_abaqus_volume);
    }

    std::shared_ptr<const MaterialDefinition> ArrudaBoyceDefinition::read_fields(archive::Reader &p_in)
    {
        const ArrudaBoyceParameters parameters{p_in.tensor(), p_in.tensor(), p_in.tensor()};
        const auto abaqus = p_in.integer();
        TORCH_CHECK(abaqus == 0 || abaqus == 1, "Invalid ArrudaBoyce volume mode.");
        return std::make_shared<ArrudaBoyceDefinition>(parameters, abaqus == 1);
    }

    std::shared_ptr<MaterialsBase> ArrudaBoyceDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<ArrudaBoyceDefinition>(*this);
        }
        return std::shared_ptr<ArrudaBoyce>(new ArrudaBoyce(std::move(definition)));
    }

    void ArrudaBoyce::prepare()
    {
        const auto &parameters = *this->m_parameters;
        this->m_kappa = parameters.m_kappa;
        TORCH_CHECK(this->m_kappa.is_floating_point(), "Bulk modulus must be floating point.");
        this->m_volume_type = this->get_definition().m_abaqus_volume ? Volume::abaqus_arruda : Volume::quadratic;

        TORCH_CHECK(parameters.m_mu.is_floating_point() && parameters.m_N.is_floating_point(),
                    "ArrudaBoyce parameters must be floating tensors.");
        this->m_mu = parameters.m_mu;
        this->m_N = parameters.m_N;
    }

    InvariantHyperelastic::Derivatives ArrudaBoyce::_derivatives(const torch::Tensor &p_I1, const torch::Tensor &) const
    {
        const auto mu = MaterialsBase::_field(this->m_mu, p_I1);
        const auto N = MaterialsBase::_field(this->m_N, p_I1);
        const auto c2 = 1. / (20. * N);
        const auto c3 = 11. / (1050. * N.square());
        const auto c4 = 19. / (7000. * N.pow(3));
        const auto c5 = 519. / (673750. * N.pow(4));
        return {mu * (.5 * (p_I1 - 3.) + c2 * (p_I1.square() - 9.) + c3 * (p_I1.pow(3) - 27.) +
                      c4 * (p_I1.pow(4) - 81.) + c5 * (p_I1.pow(5) - 243.)),
                mu * (.5 + p_I1 * (2. * c2 + p_I1 * (3. * c3 + p_I1 * (4. * c4 + p_I1 * 5. * c5)))),
                mu * (2. * c2 + p_I1 * (6. * c3 + p_I1 * (12. * c4 + p_I1 * 20. * c5))),
                {}};
    }

    void ArrudaBoyce::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected ArrudaBoyceParameters.");
        this->m_parameters = std::make_shared<Parameters>(*parameters);
    }

    std::shared_ptr<MaterialsBase> ArrudaBoyce::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<ArrudaBoyce>(new ArrudaBoyce());
        copy->m_device = p_device;
        copy->m_definition = this->m_definition;
        copy->m_parameters = this->m_parameters;
        copy->m_volume_type = this->m_volume_type;

        if (this->m_kappa.defined())
        {
            copy->m_kappa = this->m_kappa.to(p_device);
            copy->m_mu = this->m_mu.to(p_device);
            copy->m_N = this->m_N.to(p_device);
        }
        return copy;
    }
} // namespace torchfea
