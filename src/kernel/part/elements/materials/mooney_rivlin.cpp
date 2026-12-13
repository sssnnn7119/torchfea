#include "part/elements/materials/mooney_rivlin.h"

#include "serialization/archive.h"

namespace torchfea
{
    void MooneyRivlinDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_parameters.m_c10);
        p_out.tensor(this->m_parameters.m_c01);
        p_out.tensor(this->m_parameters.m_kappa);
    }

    std::shared_ptr<const MaterialDefinition> MooneyRivlinDefinition::deserialize(archive::Reader &p_in)
    {
        return std::make_shared<MooneyRivlinDefinition>(
            MooneyRivlinParameters{p_in.tensor(), p_in.tensor(), p_in.tensor()});
    }

    std::shared_ptr<MaterialsBase> MooneyRivlinDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<MooneyRivlinDefinition>(*this);
        }
        return std::shared_ptr<MooneyRivlin>(new MooneyRivlin(std::move(definition)));
    }

    MooneyRivlinRuntime::MooneyRivlinRuntime(const MooneyRivlinParameters &p_parameters,
                                             const torch::Device p_device)
        : InvariantHyperelasticRuntime(p_parameters.m_kappa, p_device, Volume::quadratic, true)
    {
        TORCH_CHECK(p_parameters.m_c10.is_floating_point() && p_parameters.m_c01.is_floating_point(),
                    "MooneyRivlin parameters must be floating tensors.");
        this->m_c10 = p_parameters.m_c10.to(p_device).clone();
        this->m_c01 = p_parameters.m_c01.to(p_device).clone();
    }

    InvariantHyperelasticRuntime::Derivatives MooneyRivlinRuntime::_derivatives(const torch::Tensor &p_I1,
                                                                                const torch::Tensor &p_I2) const
    {
        const auto c10 = this->_field(this->m_c10, p_I1);
        const auto c01 = this->_field(this->m_c01, p_I1);
        return {c10 * (p_I1 - 3.) + c01 * (p_I2 - 3.), c10, {}, c01};
    }

    void MooneyRivlin::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected MooneyRivlinParameters.");
        this->m_parameters = parameters->clone();
    }

    MooneyRivlinRuntime &MooneyRivlin::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const MooneyRivlinRuntime &MooneyRivlin::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const MooneyRivlinRuntime> MooneyRivlin::get_shared_runtime(
        const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
}  // namespace torchfea
