#include "part/elements/materials/yeoh.h"

#include "serialization/archive.h"

namespace torchfea
{
    void YeohDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_parameters.m_c1);
        p_out.tensor(this->m_parameters.m_c2);
        p_out.tensor(this->m_parameters.m_c3);
        p_out.tensor(this->m_parameters.m_kappa);
    }

    std::shared_ptr<const MaterialDefinition> YeohDefinition::deserialize(archive::Reader &p_in)
    {
        return std::make_shared<YeohDefinition>(
            YeohParameters{p_in.tensor(), p_in.tensor(), p_in.tensor(), p_in.tensor()});
    }

    std::shared_ptr<MaterialsBase> YeohDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<YeohDefinition>(*this);
        }
        return std::shared_ptr<Yeoh>(new Yeoh(std::move(definition)));
    }

    YeohRuntime::YeohRuntime(const YeohParameters &p_parameters, const torch::Device p_device)
        : InvariantHyperelasticRuntime(p_parameters.m_kappa, p_device, Volume::quadratic, false)
    {
        TORCH_CHECK(p_parameters.m_c1.is_floating_point() && p_parameters.m_c2.is_floating_point() &&
                        p_parameters.m_c3.is_floating_point(),
                    "Yeoh parameters must be floating tensors.");
        this->m_c1 = p_parameters.m_c1.to(p_device).clone();
        this->m_c2 = p_parameters.m_c2.to(p_device).clone();
        this->m_c3 = p_parameters.m_c3.to(p_device).clone();
    }

    InvariantHyperelasticRuntime::Derivatives YeohRuntime::_derivatives(const torch::Tensor &p_I1,
                                                                        const torch::Tensor &) const
    {
        const auto c1 = this->_field(this->m_c1, p_I1);
        const auto c2 = this->_field(this->m_c2, p_I1);
        const auto c3 = this->_field(this->m_c3, p_I1);
        const auto x = p_I1 - 3.;
        return {x * (c1 + x * (c2 + x * c3)), c1 + x * (2. * c2 + 3. * c3 * x), 2. * c2 + 6. * c3 * x, {}};
    }

    void Yeoh::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected YeohParameters.");
        this->m_parameters = parameters->clone();
    }

    YeohRuntime &Yeoh::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const YeohRuntime &Yeoh::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const YeohRuntime> Yeoh::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
}  // namespace torchfea
