#include "part/elements/materials/linear_elastic.h"

#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        /// Evaluates the two Lame constants with the deformation tensor options.
        ///
        /// @param[in] p_values Prepared runtime constants with integration-point broadcasting.
        /// @param[in] p_F Deformation gradients [element,quadrature,3,3].
        /// @return First Lame constant and shear modulus, retaining parameter graphs.
        std::pair<torch::Tensor, torch::Tensor> lame(const LinearElasticRuntime &p_values,
                                                     const torch::Tensor &p_F)
        {
            TORCH_CHECK(p_values.m_E.defined() && p_values.m_nu.defined(),
                        "Material runtime has no constitutive parameters.");
            const auto young_modulus = p_values.m_E.to(p_F);
            const auto nu = p_values.m_nu.to(p_F);
            return {young_modulus * nu / ((1 + nu) * (1 - 2 * nu)), young_modulus / (2 * (1 + nu))};
        }
    }  // namespace

    void LinearElasticDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_parameters.m_E);
        p_out.tensor(this->m_parameters.m_nu);
    }

    std::shared_ptr<const MaterialDefinition> LinearElasticDefinition::deserialize(archive::Reader &p_in)
    {
        return std::make_shared<LinearElasticDefinition>(
            LinearElasticParameters{p_in.tensor(), p_in.tensor()});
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

    LinearElasticRuntime::LinearElasticRuntime(const LinearElasticParameters &p_parameters,
                                               const torch::Device p_device)
    {
        const auto &parameters = p_parameters;
        TORCH_CHECK(parameters.m_E.defined() && parameters.m_E.is_floating_point() &&
                        parameters.m_nu.defined() && parameters.m_nu.is_floating_point(),
                    "Elastic constants must be floating tensors.");
        this->m_E = parameters.m_E.to(p_device).clone();
        this->m_nu = parameters.m_nu.to(p_device).clone();
        this->m_device = this->m_E.device();
    }

    torch::Tensor LinearElasticRuntime::strain_energy_density_C3(const torch::Tensor &p_F) const
    {
        const auto [lambda, mu] = lame(*this, p_F);
        const auto strain = (p_F.transpose(-2, -1).matmul(p_F) - torch::eye(3, p_F.options())) * .5;
        const auto trace = strain.diagonal(0, -2, -1).sum(-1);
        return .5 * lambda * trace.square() + mu * strain.square().sum({-2, -1});
    }

    std::pair<torch::Tensor, torch::Tensor>
    LinearElasticRuntime::material_Constitutive_C3(const torch::Tensor &p_F, const bool p_tangent) const
    {
        const auto [lambda, mu] = lame(*this, p_F);
        const auto identity = torch::eye(3, p_F.options());
        const auto strain = (p_F.transpose(-2, -1).matmul(p_F) - identity) * .5;
        const auto second_piola =
            (lambda * strain.diagonal(0, -2, -1).sum(-1)).unsqueeze(-1).unsqueeze(-1) * identity +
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
        {
            return p_x.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1);
        };
        return {first_piola, torch::einsum("ik,...lj->...ijkl", {identity, second_piola}) +
                                 expand(lambda) * torch::einsum("...ij,...kl->...ijkl", {p_F, p_F}) +
                                 expand(mu) * (torch::einsum("...il,...kj->...ijkl", {p_F, p_F}) +
                                               torch::einsum("...ik,jl->...ijkl", {b, identity}))};
    }

    void LinearElastic::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected LinearElasticParameters.");
        this->m_parameters = parameters->clone();
    }

    LinearElasticRuntime &LinearElastic::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const LinearElasticRuntime &LinearElastic::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const LinearElasticRuntime> LinearElastic::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
}  // namespace torchfea
