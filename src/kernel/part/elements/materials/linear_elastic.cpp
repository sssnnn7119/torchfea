#include "part/elements/materials/linear_elastic.h"

#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        const bool registered =
            MaterialDefinition::register_type<LinearElasticDefinition>(); ///< Registers the LinearElastic definition.
    } // namespace

    void LinearElasticDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_parameters.m_E);
        p_out.tensor(this->m_parameters.m_nu);
    }

    std::shared_ptr<const MaterialDefinition> LinearElasticDefinition::read_fields(archive::Reader &p_in)
    {
        return std::make_shared<LinearElasticDefinition>(LinearElasticParameters{p_in.tensor(), p_in.tensor()});
    }

    std::shared_ptr<MaterialsBase> LinearElasticDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<LinearElasticDefinition>(*this);
        }
        return std::shared_ptr<LinearElastic>(new LinearElastic(std::move(definition)));
    }

    void LinearElastic::prepare()
    {
        const auto &parameters = *this->m_parameters;
        TORCH_CHECK(parameters.m_E.defined() && parameters.m_E.is_floating_point() && parameters.m_nu.defined() &&
                        parameters.m_nu.is_floating_point(),
                    "Elastic constants must be floating tensors.");
        this->m_E = parameters.m_E;
        this->m_nu = parameters.m_nu;
    }

    std::pair<torch::Tensor, torch::Tensor> LinearElastic::_lame(const torch::Tensor &p_F) const
    {
        TORCH_CHECK(this->m_E.defined() && this->m_nu.defined(),
                    "Prepare the material before evaluating its constitutive law.");
        const auto young_modulus = this->m_E.to(p_F);
        const auto nu = this->m_nu.to(p_F);
        return {young_modulus * nu / ((1 + nu) * (1 - 2 * nu)), young_modulus / (2 * (1 + nu))};
    }

    torch::Tensor LinearElastic::strain_energy_density_C3(const torch::Tensor &p_F) const
    {
        const auto [lambda, mu] = this->_lame(p_F);
        const auto strain = (p_F.transpose(-2, -1).matmul(p_F) - torch::eye(3, p_F.options())) * .5;
        const auto trace = strain.diagonal(0, -2, -1).sum(-1);
        return .5 * lambda * trace.square() + mu * strain.square().sum({-2, -1});
    }

    std::pair<torch::Tensor, torch::Tensor> LinearElastic::material_Constitutive_C3(const torch::Tensor &p_F,
                                                                                    const bool p_tangent) const
    {
        const auto [lambda, mu] = this->_lame(p_F);
        const auto identity = torch::eye(3, p_F.options());
        const auto strain = (p_F.transpose(-2, -1).matmul(p_F) - identity) * .5;
        const auto second_piola = (lambda * strain.diagonal(0, -2, -1).sum(-1)).unsqueeze(-1).unsqueeze(-1) * identity +
                                  (2 * mu).unsqueeze(-1).unsqueeze(-1) * strain;
        const auto first_piola = p_F.matmul(second_piola);
        if (!p_tangent)
        {
            return {first_piola, {}};
        }
        const auto b = p_F.matmul(p_F.transpose(-2, -1));

        /// Adds constitutive-index axes to an integration-point scalar field.
        ///
        /// @param[in] p_x Scalar field broadcastable to [element,quadrature].
        /// @return View with four trailing singleton axes for constitutive broadcasting.
        const auto expand = [](const torch::Tensor &p_x)
        { return p_x.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1); };
        return {first_piola, torch::einsum("ik,...lj->...ijkl", {identity, second_piola}) +
                                 expand(lambda) * torch::einsum("...ij,...kl->...ijkl", {p_F, p_F}) +
                                 expand(mu) * (torch::einsum("...il,...kj->...ijkl", {p_F, p_F}) +
                                               torch::einsum("...ik,jl->...ijkl", {b, identity}))};
    }

    void LinearElastic::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected LinearElasticParameters.");
        this->m_parameters = std::make_shared<Parameters>(*parameters);
    }

    std::shared_ptr<MaterialsBase> LinearElastic::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<LinearElastic>(new LinearElastic());
        copy->m_device = p_device;
        copy->m_definition = this->m_definition;
        copy->m_parameters = this->m_parameters;

        if (this->m_E.defined())
        {
            copy->m_E = this->m_E.to(p_device);
            copy->m_nu = this->m_nu.to(p_device);
        }
        return copy;
    }
} // namespace torchfea
