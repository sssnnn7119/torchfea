#include "part/elements/materials/neo_hookean.h"

#include "serialization/archive.h"

namespace torchfea
{

    void NeoHookeanDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_parameters.m_mu);
        p_out.tensor(this->m_parameters.m_kappa);
    }

    std::shared_ptr<const MaterialDefinition> NeoHookeanDefinition::deserialize(archive::Reader &p_in)
    {
        return std::make_shared<NeoHookeanDefinition>(
            NeoHookeanParameters{p_in.tensor(), p_in.tensor()});
    }

    std::shared_ptr<MaterialsBase> NeoHookeanDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<NeoHookeanDefinition>(*this);
        }
        return std::shared_ptr<NeoHookean>(new NeoHookean(std::move(definition)));
    }

    NeoHookeanRuntime::NeoHookeanRuntime(const NeoHookeanParameters &p_parameters,
                                         const torch::Device p_device)
    {
        TORCH_CHECK(p_parameters.m_mu.defined() && p_parameters.m_mu.is_floating_point() &&
                        p_parameters.m_kappa.defined() && p_parameters.m_kappa.is_floating_point(),
                    "Neo-Hookean moduli must be floating tensors.");
        this->m_mu = p_parameters.m_mu.to(p_device).clone();
        this->m_kappa = p_parameters.m_kappa.to(p_device).clone();
        this->m_device = this->m_mu.device();
    }

    torch::Tensor NeoHookeanRuntime::strain_energy_density_C3(const torch::Tensor &p_F) const
    {
        TORCH_CHECK(this->m_mu.defined() && this->m_kappa.defined(),
                    "Material runtime has no constitutive parameters.");
        const auto jacobian = p_F.det();
        const auto invariant = p_F.square().sum({-1, -2}) * jacobian.pow(-2. / 3.);
        return this->m_mu.to(p_F) / 2 * (invariant - 3) + this->m_kappa.to(p_F) / 2 * (jacobian - 1).square();
    }

    std::pair<torch::Tensor, torch::Tensor>
    NeoHookeanRuntime::material_Constitutive_C3(const torch::Tensor &p_F, const bool p_tangent) const
    {
        TORCH_CHECK(this->m_mu.defined() && this->m_kappa.defined(),
                    "Material runtime has no constitutive parameters.");
        const auto inverse = p_F.inverse();
        const auto determinant = p_F.det();
        const auto isochoric = determinant.pow(-2. / 3.);
        const auto invariant = p_F.square().sum({-1, -2}) * isochoric;
        const auto jacobian = determinant.unsqueeze(-1).unsqueeze(-1);
        const auto mu = this->m_mu.to(p_F).unsqueeze(-1).unsqueeze(-1);
        const auto kappa = this->m_kappa.to(p_F).unsqueeze(-1).unsqueeze(-1);
        const auto mu_isochoric = mu * isochoric.unsqueeze(-1).unsqueeze(-1);
        const auto ft_mu_isochoric = p_F.transpose(-1, -2) * mu_isochoric;
        const auto mu_invariant_inverse = mu * invariant.unsqueeze(-1).unsqueeze(-1) * inverse;
        const auto kappa_jacobian_inverse = kappa * jacobian * inverse;
        const auto stress_transposed =
            ft_mu_isochoric - mu_invariant_inverse / 3. + kappa_jacobian_inverse * (jacobian - 1);
        if (!p_tangent)
        {
            return {stress_transposed.transpose(-1, -2), {}};
        }
        auto tangent = torch::einsum("eqij,eqlk->eqijkl", {-2. / 3. * ft_mu_isochoric +
                                                               kappa_jacobian_inverse * (2 * jacobian - 1) +
                                                               2. / 9. * mu_invariant_inverse,
                                                           inverse});
        tangent = tangent + torch::einsum("eqij,eqkl->eqijkl", {-2. / 3. * mu_isochoric * inverse, p_F});
        tangent =
            tangent +
            torch::einsum("eqik,eqlj->eqijkl",
                          {mu_invariant_inverse / 3. - kappa_jacobian_inverse * (jacobian - 1), inverse});
        using torch::indexing::Slice;
        for (int row = 0; row < 3; ++row)
        {
            for (int column = 0; column < 3; ++column)
            {
                tangent.index({Slice(), Slice(), row, column, column, row}) +=
                    mu_isochoric.squeeze(-1).squeeze(-1);
            }
        }
        return {stress_transposed.transpose(-1, -2), tangent.transpose(-4, -3)};
    }

    void NeoHookean::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected NeoHookeanParameters.");
        this->m_parameters = parameters->clone();
    }

    NeoHookeanRuntime &NeoHookean::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const NeoHookeanRuntime &NeoHookean::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const NeoHookeanRuntime> NeoHookean::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
}  // namespace torchfea
