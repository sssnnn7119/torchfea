#include "part/elements/materials/neo_hookean.h"

#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        const bool registered =
            MaterialDefinition::register_type<NeoHookeanDefinition>(); ///< Registers the NeoHookean definition.
    } // namespace

    void NeoHookeanDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_parameters.m_mu);
        p_out.tensor(this->m_parameters.m_kappa);
    }

    std::shared_ptr<const MaterialDefinition> NeoHookeanDefinition::read_fields(archive::Reader &p_in)
    {
        return std::make_shared<NeoHookeanDefinition>(NeoHookeanParameters{p_in.tensor(), p_in.tensor()});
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

    void NeoHookean::prepare()
    {
        const auto &parameters = *this->m_parameters;

        TORCH_CHECK(parameters.m_mu.defined() && parameters.m_mu.is_floating_point() && parameters.m_kappa.defined() &&
                        parameters.m_kappa.is_floating_point(),
                    "Neo-Hookean moduli must be floating tensors.");
        this->m_mu = parameters.m_mu;
        this->m_kappa = parameters.m_kappa;
    }

    torch::Tensor NeoHookean::strain_energy_density_C3(const torch::Tensor &p_F) const
    {
        TORCH_CHECK(this->m_mu.defined() && this->m_kappa.defined(),
                    "Prepare the material before evaluating its constitutive law.");
        const auto jacobian = p_F.det();
        const auto invariant = p_F.square().sum({-1, -2}) * jacobian.pow(-2. / 3.);
        return this->m_mu.to(p_F) / 2 * (invariant - 3) + this->m_kappa.to(p_F) / 2 * (jacobian - 1).square();
    }

    std::pair<torch::Tensor, torch::Tensor> NeoHookean::material_Constitutive_C3(const torch::Tensor &p_F,
                                                                                 const bool p_tangent) const
    {
        TORCH_CHECK(this->m_mu.defined() && this->m_kappa.defined(),
                    "Prepare the material before evaluating its constitutive law.");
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
        const auto correction = mu_invariant_inverse / 3.;
        const auto volumetric = kappa_jacobian_inverse * (jacobian - 1);
        const auto stress_transposed = ft_mu_isochoric - correction + volumetric;
        if (!p_tangent)
        {
            return {stress_transposed.transpose(-1, -2), {}};
        }
        auto tangent = torch::einsum(
            "eqij,eqlk->eqijkl",
            {-2. / 3. * ft_mu_isochoric + kappa_jacobian_inverse * (2 * jacobian - 1) + 2. / 9. * mu_invariant_inverse,
             inverse});
        tangent = tangent + torch::einsum("eqij,eqkl->eqijkl", {-2. / 3. * mu_isochoric * inverse, p_F});
        tangent = tangent + torch::einsum("eqik,eqlj->eqijkl", {correction - volumetric, inverse});
        using torch::indexing::Slice;
        const auto shear = mu_isochoric.squeeze(-1).squeeze(-1);
        for (int row = 0; row < 3; ++row)
        {
            for (int column = 0; column < 3; ++column)
            {
                tangent.index({Slice(), Slice(), row, column, column, row}) += shear;
            }
        }
        return {stress_transposed.transpose(-1, -2), tangent.transpose(-4, -3)};
    }

    void NeoHookean::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected NeoHookeanParameters.");
        this->m_parameters = std::make_shared<Parameters>(*parameters);
    }

    std::shared_ptr<MaterialsBase> NeoHookean::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<NeoHookean>(new NeoHookean());
        copy->m_device = p_device;
        copy->m_definition = this->m_definition;
        copy->m_parameters = this->m_parameters;

        if (this->m_mu.defined())
        {
            copy->m_mu = this->m_mu.to(p_device);
            copy->m_kappa = this->m_kappa.to(p_device);
        }
        return copy;
    }
} // namespace torchfea
