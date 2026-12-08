#include "model/elements/materials/ogden.h"

#include "detail/tensor_graph.h"

#include <stdexcept>
#include <limits>
#include <numbers>
#include <vector>

namespace torchfea
{
    using torch::indexing::Ellipsis;
    using torch::indexing::None;
    using torch::indexing::Slice;

    namespace
    {
        /// Returns the precision limit for a floating-point deformation tensor.
        double finfo_eps(at::ScalarType p_dtype)
        {
            switch (p_dtype)
            {
            case at::kDouble:
                return std::numeric_limits<double>::epsilon();
            case at::kFloat:
                return std::numeric_limits<float>::epsilon();
            case at::kHalf:
                return 0x1p-10;
            case at::kBFloat16:
                return 0x1p-7;
            default:
                throw std::invalid_argument("Expected a floating point deformation tensor");
            }
        }

        /// Returns the smallest positive normal used to normalize an eigenvector.
        double finfo_tiny(at::ScalarType p_dtype)
        {
            if (p_dtype == at::kDouble)
            {
                return std::numeric_limits<double>::min();
            }
            if (p_dtype == at::kHalf)
            {
                return 0x1p-14;
            }
            return std::numeric_limits<float>::min();
        }

        /// Appends the two gather dimensions from the Python starred shape expression.
        torch::Tensor expand_last(const torch::Tensor &p_value, at::IntArrayRef p_shape, int64_t p_first,
                                  int64_t p_second)
        {
            auto shape = p_shape.vec();
            shape.push_back(p_first);
            shape.push_back(p_second);
            return p_value.expand(shape);
        }
    } // namespace
    Ogden::Ogden(std::variant<double, torch::Tensor> p_mu, std::variant<double, torch::Tensor> p_alpha,
                 std::variant<double, torch::Tensor> p_kappa)
    {
        this->m_mu = InvariantHyperelastic::_as_parameter(p_mu).reshape({-1});
        this->m_alpha = InvariantHyperelastic::_as_parameter(p_alpha).reshape({-1});
        this->m_kappa = InvariantHyperelastic::_as_parameter(p_kappa);
        if (this->m_mu.numel() != this->m_alpha.numel())
        {
            throw std::invalid_argument("Ogden mu and alpha must have the same number of terms");
        }
        if (torch::any(this->m_alpha == 0).item<bool>())
        {
            throw std::invalid_argument("Ogden alpha terms must be non-zero");
        }
    }

    torch::Tensor Ogden::_symmetric_eigenvalues_3x3(torch::Tensor p_C)
    {
        p_C = 0.5 * (p_C + p_C.transpose(-1, -2));
        const auto dtype = p_C.scalar_type();
        const auto eye = torch::eye(3, p_C.options());
        const auto trace = torch::diagonal(p_C, 0, -2, -1).sum(-1);
        const auto mean = trace / 3.0;
        const auto centered = p_C - mean.index({Ellipsis, None, None}) * eye;
        const auto p = torch::sqrt((centered * centered).sum({-1, -2}) / 6.0);

        const auto scale = torch::maximum(p_C.abs().amax({-1, -2}), torch::ones_like(mean));
        const auto repeated = p <= 100.0 * finfo_eps(dtype) * scale;
        const auto p_safe = torch::where(repeated, torch::ones_like(p), p);
        const auto b00 = centered.index({Ellipsis, 0, 0});
        const auto b01 = centered.index({Ellipsis, 0, 1});
        const auto b02 = centered.index({Ellipsis, 0, 2});
        const auto b10 = centered.index({Ellipsis, 1, 0});
        const auto b11 = centered.index({Ellipsis, 1, 1});
        const auto b12 = centered.index({Ellipsis, 1, 2});
        const auto b20 = centered.index({Ellipsis, 2, 0});
        const auto b21 = centered.index({Ellipsis, 2, 1});
        const auto b22 = centered.index({Ellipsis, 2, 2});
        const auto determinant =
            b00 * (b11 * b22 - b12 * b21) - b01 * (b10 * b22 - b12 * b20) + b02 * (b10 * b21 - b11 * b20);
        const auto r = determinant / (2.0 * torch::pow(p_safe, 3));
        const auto phi = torch::acos(r.clamp(-1.0, 1.0)) / 3.0;

        auto roots = torch::stack({mean + 2.0 * p * torch::cos(phi),
                                   mean + 2.0 * p * torch::cos(phi + 2.0 * std::numbers::pi / 3.0),
                                   mean + 2.0 * p * torch::cos(phi + 4.0 * std::numbers::pi / 3.0)},
                                  -1);
        roots = std::get<0>(torch::sort(roots, -1));
        return torch::where(repeated.index({Ellipsis, None}), mean.index({Ellipsis, None}).expand_as(roots),
                            roots);
    }

    torch::Tensor Ogden::_normalize_vector(const torch::Tensor &p_vector)
    {
        const auto tiny = finfo_tiny(p_vector.scalar_type());
        const auto norm = torch::sqrt((p_vector * p_vector).sum(-1, true));
        return p_vector / norm.clamp_min(tiny);
    }

    std::pair<torch::Tensor, torch::Tensor> Ogden::_symmetric_eigensystem_3x3(torch::Tensor p_C)
    {
        p_C = 0.5 * (p_C + p_C.transpose(-1, -2));
        const auto eigenvalues = Ogden::_symmetric_eigenvalues_3x3(p_C);
        const auto eye = torch::eye(3, p_C.options());
        const auto matrix = p_C.unsqueeze(-3) - eigenvalues.index({Ellipsis, Slice(), None, None}) * eye;
        const auto row0 = matrix.index({Ellipsis, 0, Slice()});
        const auto row1 = matrix.index({Ellipsis, 1, Slice()});
        const auto row2 = matrix.index({Ellipsis, 2, Slice()});
        const auto candidates = torch::stack(
            {torch::cross(row0, row1, -1), torch::cross(row0, row2, -1), torch::cross(row1, row2, -1)}, -2);
        const auto candidate_norms = (candidates * candidates).sum(-1);
        const auto best_candidate = candidate_norms.argmax(-1);
        const auto gather_index =
            expand_last(best_candidate.index({Ellipsis, None, None}), best_candidate.sizes(), 1, 3);
        auto vectors = candidates.gather(-2, gather_index).squeeze(-2);
        vectors = Ogden::_normalize_vector(vectors);

        const auto scale =
            torch::maximum(p_C.abs().amax({-1, -2}), torch::ones_like(eigenvalues.index({Ellipsis, 0})));
        const auto tolerance = 100.0 * finfo_eps(p_C.scalar_type()) * scale;
        const auto low_double =
            (eigenvalues.index({Ellipsis, 1}) - eigenvalues.index({Ellipsis, 0})).abs() <= tolerance;
        const auto high_double =
            (eigenvalues.index({Ellipsis, 2}) - eigenvalues.index({Ellipsis, 1})).abs() <= tolerance;
        const auto triple = low_double & high_double;

        // lambda_2 is the unique root for a low double eigenvalue.
        const auto unique_high = vectors.index({Ellipsis, 2, Slice()});
        const auto axis_high = unique_high.abs().argmin(-1);
        const auto base_high = eye.index({axis_high});
        const auto low_v0 = Ogden::_normalize_vector(torch::cross(unique_high, base_high, -1));
        const auto low_v1 = Ogden::_normalize_vector(torch::cross(unique_high, low_v0, -1));
        const auto low_basis = torch::stack({low_v0, low_v1, unique_high}, -1);

        // lambda_0 is the unique root for a high double eigenvalue.
        const auto unique_low = vectors.index({Ellipsis, 0, Slice()});
        const auto axis_low = unique_low.abs().argmin(-1);
        const auto base_low = eye.index({axis_low});
        const auto high_v1 = Ogden::_normalize_vector(torch::cross(unique_low, base_low, -1));
        const auto high_v2 = Ogden::_normalize_vector(torch::cross(unique_low, high_v1, -1));
        const auto high_basis = torch::stack({unique_low, high_v1, high_v2}, -1);

        auto eigensystem = vectors.transpose(-1, -2);
        eigensystem = torch::where(low_double.index({Ellipsis, None, None}), low_basis, eigensystem);
        eigensystem = torch::where(high_double.index({Ellipsis, None, None}), high_basis, eigensystem);
        eigensystem = torch::where(triple.index({Ellipsis, None, None}), eye, eigensystem);
        return {eigenvalues, eigensystem};
    }

    std::array<torch::Tensor, 6> Ogden::_spectral_quantities(const torch::Tensor &p_F,
                                                             const torch::Tensor &p_J) const
    {
        const auto C = torch::matmul(p_F.transpose(-1, -2), p_F);
        const auto [eigenvalues, eigenvectors] = this->_symmetric_eigensystem_3x3(C);

        const auto alpha = this->m_alpha.to(p_F.device(), p_F.scalar_type());
        const auto exponent = alpha.reshape({1, 1, 1, -1}) / 2.0;
        const auto powers = torch::pow(eigenvalues.index({Ellipsis, None}), exponent);
        const auto stretch_power_sum = powers.sum(-2);
        const auto q = torch::pow(p_J.index({Ellipsis, None}), -alpha.reshape({1, 1, -1}) / 3.0);

        // H_p = d tr(C**(alpha_p/2))/dC in the principal basis.
        auto h = exponent * torch::pow(eigenvalues.index({Ellipsis, None}), exponent - 1.0);
        h = h.permute({0, 1, 3, 2});
        const auto H = torch::einsum("geai,gemi,gebi->gemab", {eigenvectors, h, eigenvectors});
        return {C, eigenvalues, eigenvectors, stretch_power_sum, q, H};
    }

    torch::Tensor Ogden::strain_energy_density_C3(const torch::Tensor &p_F, const torch::Tensor &p_I1,
                                                  torch::Tensor p_J) const
    {
        if (!p_J.defined())
        {
            p_J = p_F.det();
        }
        const auto C = torch::matmul(p_F.transpose(-1, -2), p_F);
        const auto eigenvalues = this->_symmetric_eigenvalues_3x3(C);
        const auto alpha = this->m_alpha.to(p_F.device(), p_F.scalar_type());
        const auto exponent = alpha.reshape({1, 1, 1, -1}) / 2.0;
        const auto stretch_power_sum = torch::pow(eigenvalues.index({Ellipsis, None}), exponent).sum(-2);
        const auto q = torch::pow(p_J.index({Ellipsis, None}), -alpha.reshape({1, 1, -1}) / 3.0);
        const auto mu = this->m_mu.to(p_F.device(), p_F.scalar_type());
        const auto coefficients = 2.0 * mu / torch::pow(alpha, 2);
        const auto kappa = InvariantHyperelastic::_parameter_field(this->m_kappa, p_F);
        return (coefficients.reshape({1, 1, -1}) * (q * stretch_power_sum - 3.0)).sum(-1) +
               0.5 * kappa * torch::pow(p_J - 1.0, 2);
    }

    std::pair<torch::Tensor, torch::Tensor> Ogden::material_Constitutive_C3(const torch::Tensor &p_F,
                                                                            torch::Tensor p_J,
                                                                            torch::Tensor p_Jneg,
                                                                            torch::Tensor p_invF,
                                                                            torch::Tensor p_I1) const
    {
        if (!p_J.defined())
        {
            p_J = p_F.det();
        }
        if (!p_invF.defined())
        {
            p_invF = p_F.inverse();
        }
        const auto kappa = InvariantHyperelastic::_parameter_field(this->m_kappa, p_F);
        return this->_material_Constitutive_C3_core(p_F, p_J, p_invF, kappa);
    }

    std::pair<torch::Tensor, torch::Tensor> Ogden::_material_Constitutive_C3_core(
        const torch::Tensor &p_F, const torch::Tensor &p_J, const torch::Tensor &p_invF,
        const torch::Tensor &p_kappa) const
    {
        const auto [C, eigenvalues, eigenvectors, stretch_power_sum, q, H] =
            this->_spectral_quantities(p_F, p_J);
        const auto Cinv = torch::matmul(p_invF, p_invF.transpose(-1, -2));
        const auto mu = this->m_mu.to(p_F.device(), p_F.scalar_type());
        const auto alpha = this->m_alpha.to(p_F.device(), p_F.scalar_type());
        const auto coefficients = 2.0 * mu / torch::pow(alpha, 2);

        // A_iso = dW_iso/dC, computed term-by-term in the principal basis.
        const auto alpha_modes = alpha.reshape({1, 1, -1, 1, 1});
        const auto B_modes = H - alpha_modes * stretch_power_sum.index({Ellipsis, Slice(), None, None}) *
                                     Cinv.index({Slice(), Slice(), None, Slice(), Slice()}) / 6.0;
        const auto A_modes =
            coefficients.reshape({1, 1, -1, 1, 1}) * q.index({Ellipsis, Slice(), None, None}) * B_modes;
        auto A = A_modes.sum(-3);

        const auto J_C = 0.5 * p_J.index({Ellipsis, None, None}) * Cinv;
        const auto WJ = p_kappa * (p_J - 1.0);
        A = A + WJ.index({Ellipsis, None, None}) * J_C;
        const auto s = 2.0 * torch::matmul(A, p_F.transpose(-1, -2));

        const auto eye = torch::eye(3, p_F.options());
        const auto dC =
            torch::einsum("al,gekb->geklab", {eye, p_F}) + torch::einsum("geka,bl->geklab", {p_F, eye});
        const auto dJ = p_J.index({Ellipsis, None, None}) * p_invF.transpose(-1, -2);
        const auto dCinv = -torch::einsum("geam,geklmn,genb->geklab", {Cinv, dC, Cinv});

        // Spectral derivative dH_p/dC.  The off-diagonal divided difference
        // is replaced by h'_p at coincident eigenvalues.
        const auto eig_i = eigenvalues.index({Ellipsis, Slice(), None});
        const auto eig_j = eigenvalues.index({Ellipsis, None, Slice()});
        const auto eig_difference = eig_i - eig_j;
        const auto mode_p = (alpha / 2.0).reshape({1, 1, -1, 1, 1});
        const auto h_modes =
            ((alpha / 2.0).reshape({1, 1, 1, -1}) *
             torch::pow(eigenvalues.index({Ellipsis, None}), (alpha / 2.0).reshape({1, 1, 1, -1}) - 1.0))
                .permute({0, 1, 3, 2});
        const auto h_i = h_modes.index({Ellipsis, Slice(), None});
        const auto h_j = h_modes.index({Ellipsis, None, Slice()});
        const auto midpoint = 0.5 * (eig_i + eig_j);
        const auto h_prime_midpoint =
            mode_p * (mode_p - 1.0) *
            torch::pow(midpoint.index({Slice(), Slice(), None, Slice(), Slice()}), mode_p - 2.0);
        const auto scale =
            torch::maximum(eigenvalues.amax(-1), torch::ones_like(eigenvalues.index({Ellipsis, 0})));
        const auto repeated =
            eig_difference.abs() <= 100.0 * finfo_eps(p_F.scalar_type()) * scale.index({Ellipsis, None, None});
        const auto safe_difference = torch::where(repeated, torch::ones_like(eig_difference), eig_difference);
        const auto divided_difference =
            torch::where(repeated.index({Ellipsis, None, Slice(), Slice()}), h_prime_midpoint,
                         (h_i - h_j) / safe_difference.index({Ellipsis, None, Slice(), Slice()}));

        const auto dC_eigen = torch::einsum("geai,geklab,gebj->geklij", {eigenvectors, dC, eigenvectors});
        const auto dH_eigen = divided_difference.index({Ellipsis, None, None, Slice(), Slice()}) *
                              dC_eigen.index({Slice(), Slice(), None, Ellipsis});
        auto dH = torch::einsum("geai,gemklij,gebj->gemklab", {eigenvectors, dH_eigen, eigenvectors});
        dH = dH.permute({0, 1, 3, 4, 2, 5, 6});
        const auto dS = torch::einsum("gemab,geklab->gemkl", {H, dC}).permute({0, 1, 3, 4, 2});
        const auto dq = -alpha.reshape({1, 1, -1}) / 3.0 * q.index({Ellipsis, None, None, Slice()}) *
                        dJ.index({Ellipsis, None}) / p_J.index({Ellipsis, None, None, None});
        const auto alpha_derivative = alpha.reshape({1, 1, 1, 1, -1, 1, 1});
        const auto dB =
            dH - alpha_derivative / 6.0 *
                     (dS.index({Ellipsis, None, None}) *
                          Cinv.index({Slice(), Slice(), None, None, None, Slice(), Slice()}) +
                      stretch_power_sum.index({Slice(), Slice(), None, None, Slice(), None, None}) *
                          dCinv.index({Slice(), Slice(), Slice(), Slice(), None, Slice(), Slice()}));
        const auto dA_iso = (coefficients.reshape({1, 1, 1, 1, -1, 1, 1}) *
                             (dq.index({Ellipsis, None, None}) *
                                  B_modes.index({Slice(), Slice(), None, None, Slice(), Slice(), Slice()}) +
                              q.index({Slice(), Slice(), None, None, Slice(), None, None}) * dB))
                                .sum(-3);

        const auto dJ_C =
            0.5 * dJ.index({Ellipsis, None, None}) * Cinv.index({Ellipsis, None, None, Slice(), Slice()}) +
            0.5 * p_J.index({Ellipsis, None, None, None, None}) * dCinv;
        const auto dA = dA_iso +
                        (p_kappa.index({Ellipsis, None, None}) * dJ).index({Ellipsis, None, None}) *
                            J_C.index({Ellipsis, None, None, Slice(), Slice()}) +
                        WJ.index({Ellipsis, None, None, None, None}) * dJ_C;

        auto dA_Ft = torch::einsum("geklab,geib->geklai", {dA, p_F});
        dA_Ft = dA_Ft.permute({0, 1, 4, 5, 2, 3});
        const auto direct = torch::einsum("geab,bl,ik->geaikl", {A, eye, eye});
        const auto C_tangent = 2.0 * (dA_Ft + direct);
        return {s, C_tangent};
    }
    void Ogden::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->InvariantHyperelastic::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_mu);
        p_graph.detach(this->m_alpha);
        p_graph.detach(this->m_kappa);
    }
} // namespace torchfea
