#include "part/elements/materials/yeoh.h"

#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        const bool registered = MaterialDefinition::register_type<YeohDefinition>(); ///< Registers the Yeoh definition.
    } // namespace

    void YeohDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_parameters.m_c1);
        p_out.tensor(this->m_parameters.m_c2);
        p_out.tensor(this->m_parameters.m_c3);
        p_out.tensor(this->m_parameters.m_kappa);
    }

    std::shared_ptr<const MaterialDefinition> YeohDefinition::read_fields(archive::Reader &p_in)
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

    void Yeoh::prepare()
    {
        const auto &parameters = *this->m_parameters;
        this->m_kappa = parameters.m_kappa;
        TORCH_CHECK(this->m_kappa.is_floating_point(), "Bulk modulus must be floating point.");

        TORCH_CHECK(parameters.m_c1.is_floating_point() && parameters.m_c2.is_floating_point() &&
                        parameters.m_c3.is_floating_point(),
                    "Yeoh parameters must be floating tensors.");
        this->m_c1 = parameters.m_c1;
        this->m_c2 = parameters.m_c2;
        this->m_c3 = parameters.m_c3;
    }

    InvariantHyperelastic::Derivatives Yeoh::_derivatives(const torch::Tensor &p_I1, const torch::Tensor &) const
    {
        const auto c1 = MaterialsBase::_field(this->m_c1, p_I1);
        const auto c2 = MaterialsBase::_field(this->m_c2, p_I1);
        const auto c3 = MaterialsBase::_field(this->m_c3, p_I1);
        const auto x = p_I1 - 3.;
        return {x * (c1 + x * (c2 + x * c3)), c1 + x * (2. * c2 + 3. * c3 * x), 2. * c2 + 6. * c3 * x, {}};
    }

    void Yeoh::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected YeohParameters.");
        this->m_parameters = std::make_shared<Parameters>(*parameters);
    }

    std::shared_ptr<MaterialsBase> Yeoh::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<Yeoh>(new Yeoh());
        copy->m_device = p_device;
        copy->m_definition = this->m_definition;
        copy->m_parameters = this->m_parameters;

        if (this->m_kappa.defined())
        {
            copy->m_kappa = this->m_kappa.to(p_device);
            copy->m_c1 = this->m_c1.to(p_device);
            copy->m_c2 = this->m_c2.to(p_device);
            copy->m_c3 = this->m_c3.to(p_device);
        }
        return copy;
    }
} // namespace torchfea
