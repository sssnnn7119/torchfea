#include "part/elements/materials/ogden.h"

#include "serialization/archive.h"

namespace torchfea
{
    void OgdenDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_parameters.m_mu);
        p_out.tensor(this->m_parameters.m_alpha);
        p_out.tensor(this->m_parameters.m_kappa);
    }

    std::shared_ptr<const MaterialDefinition> OgdenDefinition::deserialize(archive::Reader &p_in)
    {
        return std::make_shared<OgdenDefinition>(
            OgdenParameters{p_in.tensor(), p_in.tensor(), p_in.tensor()});
    }

    std::shared_ptr<MaterialsBase> OgdenDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<OgdenDefinition>(*this);
        }
        return std::shared_ptr<Ogden>(new Ogden(std::move(definition)));
    }

    OgdenRuntime::OgdenRuntime(const OgdenParameters &p_parameters, const torch::Device p_device)
    {
        TORCH_CHECK(p_parameters.m_mu.is_floating_point() && p_parameters.m_alpha.is_floating_point() &&
                        p_parameters.m_kappa.is_floating_point(),
                    "Ogden parameters must be floating tensors.");
        TORCH_CHECK(p_parameters.m_mu.dim() <= 1 && p_parameters.m_alpha.dim() <= 1 &&
                        p_parameters.m_mu.numel() > 0 &&
                        p_parameters.m_mu.numel() == p_parameters.m_alpha.numel(),
                    "Ogden mu and alpha must have the same nonzero number of terms.");
        TORCH_CHECK((p_parameters.m_alpha != 0).all().item<bool>(), "Ogden alpha terms must be non-zero.");
        this->m_mu = p_parameters.m_mu.to(p_device).clone();
        this->m_alpha = p_parameters.m_alpha.to(p_device).clone();
        this->m_kappa = p_parameters.m_kappa.to(p_device).clone();
        this->m_device = this->m_mu.device();
    }

    torch::Tensor OgdenRuntime::strain_energy_density_C3(const torch::Tensor &p_F) const
    {
        const auto J = p_F.det();
        const auto eigenvalues = torch::linalg_eigvalsh(p_F.transpose(-1, -2).matmul(p_F));
        const auto alpha = this->m_alpha.to(p_F).flatten();
        const auto coefficients = 2. * this->m_mu.to(p_F).flatten() / alpha.square();
        const auto powers = eigenvalues.unsqueeze(-1).pow(alpha / 2.).sum(-2);
        const auto q = J.unsqueeze(-1).pow(-alpha / 3.);
        return (coefficients * (q * powers - 3.)).sum(-1) +
               .5 * this->_field(this->m_kappa, J) * (J - 1.).square();
    }

    std::pair<torch::Tensor, torch::Tensor> OgdenRuntime::material_Constitutive_C3(const torch::Tensor &p_F,
                                                                                   const bool p_tangent) const
    {
        const auto J = p_F.det();
        const auto A = p_F.inverse().transpose(-1, -2);
        const auto C = p_F.transpose(-1, -2).matmul(p_F);
        // Eigenvectors are not differentiable at repeated stretches. Differentiate
        // the matrix function itself using divided differences in this fixed basis.
        const auto [values, V] = torch::linalg_eigh(C.detach());
        const auto Vt = V.transpose(-1, -2);
        const auto left = values.unsqueeze(-1);
        const auto right = values.unsqueeze(-2);
        const auto gap = left - right;
        const auto close = gap.abs() <= 1.e-7 * (left + right);
        const auto safe_gap = torch::where(close, 1., gap);
        const auto matrix = [](const torch::Tensor &p_s)
        {
            return p_s.unsqueeze(-1).unsqueeze(-1);
        };
        const auto outer_product = [](const torch::Tensor &p_a, const torch::Tensor &p_b)
        {
            return torch::einsum("eqij,eqkl->eqijkl", {p_a, p_b});
        };
        const auto kappa = this->_field(this->m_kappa, J);
        const auto v = kappa * J * (J - 1.);
        auto stress = matrix(v) * A;
        torch::Tensor tangent, eye, dC, crossed, AA, delta;
        if (C.requires_grad())
        {
            delta = Vt.matmul(C - C.detach()).matmul(V);
        }
        if (p_tangent)
        {
            eye = torch::eye(3, p_F.options());
            const auto derivative =
                torch::einsum("al,eqkb->eqklab", {eye, p_F}) + torch::einsum("eqka,bl->eqklab", {p_F, eye});
            dC = torch::einsum("eqai,eqklab,eqbj->eqklij", {V, derivative, V});
            crossed = torch::einsum("eqil,eqkj->eqijkl", {A, A});
            AA = outer_product(A, A);
            tangent = matrix(matrix(kappa * J * (2. * J - 1.))) * AA - matrix(matrix(v)) * crossed;
        }
        const auto exponents = this->m_alpha.to(p_F).flatten();
        const auto moduli = this->m_mu.to(p_F).flatten();
        for (int64_t term = 0; term < exponents.numel(); ++term)
        {
            const auto alpha = exponents[term];
            const auto r = alpha / 2.;
            const auto b = alpha / 3.;
            const auto scale = 2. * moduli[term] / alpha.square() * J.pow(-b);
            auto X = values.pow(r).sum(-1);
            const auto h = r * values.pow(r - 1.);
            auto M = h.diag_embed();
            torch::Tensor diff, second;
            if (p_tangent || delta.defined())
            {
                diff = torch::where(close, r * (r - 1.) * ((left + right) / 2.).pow(r - 2.),
                                    (h.unsqueeze(-1) - h.unsqueeze(-2)) / safe_gap);
            }
            if (delta.defined())
            {
                // Second divided differences of h at (i,j,k) for mixed derivatives of stress.
                const auto ij = diff.unsqueeze(-1);
                const auto jk = diff.unsqueeze(-3);
                const auto ik = diff.unsqueeze(-2);
                const auto repeated = r * (r - 1.) * (r - 2.) * values.pow(r - 3.) / 2.;
                second = torch::where(
                    close.unsqueeze(-2),
                    torch::where(close.unsqueeze(-1), matrix(repeated), (ik - jk) / safe_gap.unsqueeze(-1)),
                    (ij - jk) / safe_gap.unsqueeze(-2));
                // The Jacobian adjoint differentiates the residual twice. Retain the
                // quadratic terms of tr(C^r) and its gradient in the local expansion.
                X = X + (h * delta.diagonal(0, -2, -1)).sum(-1) +
                    .5 * (diff * delta.square()).sum({-1, -2});
                M = M + diff * delta + torch::einsum("eqijk,eqij,eqjk->eqik", {second, delta, delta});
            }
            const auto gradient = V.matmul(M).matmul(Vt);
            const auto G = 2. * p_F.matmul(gradient);
            stress = stress + matrix(scale) * (G - matrix(b * X) * A);
            if (!p_tangent)
            {
                continue;
            }
            auto dM = diff.unsqueeze(2).unsqueeze(2) * dC;
            if (delta.defined())
            {
                dM = dM + torch::einsum("eqijk,eqij,eqabjk->eqabik", {second, delta, dC}) +
                     torch::einsum("eqijk,eqabij,eqjk->eqabik", {second, dC, delta});
            }
            const auto derivative = torch::einsum("eqai,eqklij,eqbj->eqklab", {V, dM, V});
            const auto H = 2. * (torch::einsum("ik,eqlj->eqijkl", {eye, gradient}) +
                                 torch::einsum("eqia,eqklaj->eqijkl", {p_F, derivative}));
            tangent = tangent + matrix(matrix(scale)) * (H - b * (outer_product(G, A) + outer_product(A, G)) +
                                                         matrix(matrix(b * X)) * (b * AA + crossed));
        }
        return {stress, tangent};
    }

    void Ogden::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected OgdenParameters.");
        this->m_parameters = parameters->clone();
    }

    OgdenRuntime &Ogden::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const OgdenRuntime &Ogden::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const OgdenRuntime> Ogden::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
}  // namespace torchfea
