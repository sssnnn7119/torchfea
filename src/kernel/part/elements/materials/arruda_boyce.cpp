#include "part/elements/materials/arruda_boyce.h"

#include "serialization/archive.h"

namespace torchfea
{
    void ArrudaBoyceDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_parameters.m_mu);
        p_out.tensor(this->m_parameters.m_N);
        p_out.tensor(this->m_parameters.m_kappa);
        p_out.integer(this->m_abaqus_volume);
    }

    std::shared_ptr<const MaterialDefinition> ArrudaBoyceDefinition::deserialize(archive::Reader &p_in)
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

    ArrudaBoyceRuntime::ArrudaBoyceRuntime(const ArrudaBoyceParameters &p_parameters,
                                           const torch::Device p_device, const bool p_abaqus_volume)
        : InvariantHyperelasticRuntime(p_parameters.m_kappa, p_device,
                                       p_abaqus_volume ? Volume::abaqus_arruda : Volume::quadratic, false)
    {
        TORCH_CHECK(p_parameters.m_mu.is_floating_point() && p_parameters.m_N.is_floating_point(),
                    "ArrudaBoyce parameters must be floating tensors.");
        this->m_mu = p_parameters.m_mu.to(p_device).clone();
        this->m_N = p_parameters.m_N.to(p_device).clone();
    }

    InvariantHyperelasticRuntime::Derivatives ArrudaBoyceRuntime::_derivatives(const torch::Tensor &p_I1,
                                                                               const torch::Tensor &) const
    {
        const auto mu = this->_field(this->m_mu, p_I1);
        const auto N = this->_field(this->m_N, p_I1);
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
        this->m_parameters = parameters->clone();
    }

    ArrudaBoyceRuntime &ArrudaBoyce::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const ArrudaBoyceRuntime &ArrudaBoyce::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const ArrudaBoyceRuntime> ArrudaBoyce::get_shared_runtime(
        const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
}  // namespace torchfea
