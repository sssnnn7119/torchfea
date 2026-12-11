#include "part/elements/materials/linear_elastic.h"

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
                        "Update the material before constitutive evaluation.");
            const auto young_modulus = p_values.m_E.to(p_F);
            const auto nu = p_values.m_nu.to(p_F);
            return {young_modulus * nu / ((1 + nu) * (1 - 2 * nu)), young_modulus / (2 * (1 + nu))};
        }
    }  // namespace
    std::shared_ptr<const MaterialsBaseRuntime>
    LinearElastic::build_runtime(const torch::Device p_device) const
    {
        auto material = std::make_shared<LinearElastic>(this->get_definition(), this->_get_parameters());
        material->update(p_device);
        return std::make_shared<LinearElasticRuntime>(std::move(material->get_runtime()));
    }
    void LinearElastic::update(const std::optional<torch::Device> p_device)
    {
        this->get_runtime().update(this->_get_parameters(), p_device);
    }
    void LinearElasticRuntime::update(const LinearElasticParameters &p_parameters,
                                      const std::optional<torch::Device> p_device)
    {
        const at::AutoGradMode guard(true);
        const auto &parameters = p_parameters;
        TORCH_CHECK(parameters.m_E.defined() && parameters.m_E.is_floating_point() &&
                        parameters.m_nu.defined() && parameters.m_nu.is_floating_point(),
                    "Elastic constants must be floating tensors.");
        const auto device = p_device.value_or(torch::Device(torch::kCPU));
        LinearElasticRuntime runtime;
        runtime.m_E = parameters.m_E.to(device).clone();
        runtime.m_nu = parameters.m_nu.to(device).clone();
        *this = std::move(runtime);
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
}  // namespace torchfea
