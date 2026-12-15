#include "part/elements/materials/mooney_rivlin.h"

#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        const bool registered =
            MaterialDefinition::register_type<MooneyRivlinDefinition>(); ///< Registers the MooneyRivlin definition.
    } // namespace

    void MooneyRivlinDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_parameters.m_c10);
        p_out.tensor(this->m_parameters.m_c01);
        p_out.tensor(this->m_parameters.m_kappa);
    }

    std::shared_ptr<const MaterialDefinition> MooneyRivlinDefinition::read_fields(archive::Reader &p_in)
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

    void MooneyRivlin::prepare()
    {
        const auto &parameters = *this->m_parameters;
        this->m_kappa = parameters.m_kappa;
        TORCH_CHECK(this->m_kappa.is_floating_point(), "Bulk modulus must be floating point.");
        this->m_second = true;

        TORCH_CHECK(parameters.m_c10.is_floating_point() && parameters.m_c01.is_floating_point(),
                    "MooneyRivlin parameters must be floating tensors.");
        this->m_c10 = parameters.m_c10;
        this->m_c01 = parameters.m_c01;
    }

    InvariantHyperelastic::Derivatives MooneyRivlin::_derivatives(const torch::Tensor &p_I1,
                                                                  const torch::Tensor &p_I2) const
    {
        const auto c10 = MaterialsBase::_field(this->m_c10, p_I1);
        const auto c01 = MaterialsBase::_field(this->m_c01, p_I1);
        return {c10 * (p_I1 - 3.) + c01 * (p_I2 - 3.), c10, {}, c01};
    }

    void MooneyRivlin::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected MooneyRivlinParameters.");
        this->m_parameters = std::make_shared<Parameters>(*parameters);
    }

    std::shared_ptr<MaterialsBase> MooneyRivlin::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<MooneyRivlin>(new MooneyRivlin());
        copy->m_device = p_device;
        copy->m_definition = this->m_definition;
        copy->m_parameters = this->m_parameters;
        copy->m_second = this->m_second;

        if (this->m_kappa.defined())
        {
            copy->m_kappa = this->m_kappa.to(p_device);
            copy->m_c10 = this->m_c10.to(p_device);
            copy->m_c01 = this->m_c01.to(p_device);
        }
        return copy;
    }
} // namespace torchfea
