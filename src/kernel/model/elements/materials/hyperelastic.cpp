#include "model/elements/materials/hyperelastic.h"
#include <limits>
#include <numbers>

namespace torchfea
{
    NeoHookean::NeoHookean(const Tensor &p_mu, const Tensor &p_kappa, bool p_cell_parameters)
        : NeoHookean(p_mu, p_kappa, p_cell_parameters, false)
    {
    }

    NeoHookean::NeoHookean(const Tensor &p_mu, const Tensor &p_kappa, bool p_cell_parameters,
                           bool p_logarithmic)
        : Materials_Base({p_mu, p_kappa}, p_cell_parameters), m_logarithmic(p_logarithmic)
    {
    }

    NeoHookeanLnJ::NeoHookeanLnJ(const Tensor &p_mu, const Tensor &p_kappa)
        : NeoHookean(p_mu, p_kappa, false, true)
    {
    }

    Tensor NeoHookean::strain_energy_density_C3(const Tensor &p_gradient) const
    {
        return energy_kernel(p_gradient, m_parameters[0], m_parameters[1], m_logarithmic);
    }

    std::tuple<Tensor, Tensor> NeoHookean::material_Constitutive_C3(const Tensor &p_gradient,
                                                        const std::optional<Tensor> &p_determinant,
                                                        const std::optional<Tensor> &p_isochoric_scale,
                                                        const std::optional<Tensor> &p_inverse,
                                                        const std::optional<Tensor> &p_first_invariant) const
    {
        return constitutive_kernel(p_gradient, m_parameters[0], m_parameters[1], m_logarithmic, p_determinant,
                                   p_isochoric_scale, p_inverse, p_first_invariant);
    }

    MaterialResponse NeoHookean::evaluate_field(const Tensor &p_gradient, at::TensorList p_parameters,
                                                bool p_derivatives, bool p_tangent) const
    {
        if (!m_logarithmic)
            return quadratic_response(p_gradient.transpose(-1, -2).reshape({-1, 3, 3}),
                                      p_parameters[0].reshape({-1}), p_parameters[1].reshape({-1}),
                                      p_derivatives, p_tangent);
        MaterialResponse response;
        response.m_energy_density = energy_kernel(p_gradient, p_parameters[0], p_parameters[1], true);
        if (p_derivatives)
        {
            auto [stress, tangent] = constitutive_kernel(p_gradient, p_parameters[0], p_parameters[1], true);
            response.m_stress = std::move(stress);
            if (p_tangent)
                response.m_elasticity = tangent.transpose(-2, -1).contiguous();
        }
        return response;
    }

    MaterialResponse NeoHookean::quadratic_response(const Tensor &p_gradient, const Tensor &p_mu,
                                                    const Tensor &p_kappa, bool p_derivatives, bool p_tangent)
    {
        const auto first = p_gradient.select(1, 0);
        const auto second = p_gradient.select(1, 1);
        const auto third = p_gradient.select(1, 2);
        const auto first_cofactor = at::cross(second, third, 1);
        const auto jacobian = (first * first_cofactor).sum(1);
        const auto isochoric_scale = jacobian.pow(-2.0 / 3);
        const auto trace = p_gradient.square().sum({1, 2}) * isochoric_scale;
        MaterialResponse response;
        response.m_energy_density = (p_mu * (trace - 3) + p_kappa * (jacobian - 1).square()) / 2;
        if (p_derivatives)
        {
            // The native gradient stores reference directions in rows (the transpose of Python F).
            const auto inverse_transpose =
                at::stack({first_cofactor, at::cross(third, first, 1), at::cross(first, second, 1)}, 1) /
                jacobian.view({-1, 1, 1});
            const auto shear = (p_mu * isochoric_scale).view({-1, 1, 1});
            const auto pressure = (p_kappa * jacobian * (jacobian - 1) - p_mu * trace / 3).view({-1, 1, 1});
            const auto bulk =
                (p_kappa * jacobian * (2 * jacobian - 1) + (2.0 / 9) * p_mu * trace).view({-1, 1, 1});
            response.m_stress = shear * p_gradient + pressure * inverse_transpose;
            if (!p_tangent)
            {
                return response;
            }
            const auto coupling = (-2.0 / 3) * shear * p_gradient;
            response.m_elasticity =
                at::einsum("eij,ekl->eijkl", {bulk * inverse_transpose + coupling, inverse_transpose})
                    .contiguous();
            response.m_elasticity += at::einsum("eij,ekl->eijkl", {inverse_transpose, coupling});
            response.m_elasticity -=
                at::einsum("eil,ekj->eijkl", {pressure * inverse_transpose, inverse_transpose});
            // dF_ij/dF_kl is the identity on the nine gradient components.
            response.m_elasticity.view({-1, 9, 9}).diagonal(0, 1, 2).add_(shear.view({-1, 1}));
        }
        return response;
    }
    Tensor NeoHookean::energy_kernel(const Tensor &p_gradient, const Tensor &p_mu, const Tensor &p_kappa,
                                     bool p_logarithmic)
    {
        const auto J = p_gradient.det();
        const auto I1 = p_gradient.square().sum({-1, -2}) * J.pow(-2. / 3);
        const auto volume = p_logarithmic ? J.log() : J - 1;
        return p_mu / 2 * (I1 - 3) + p_kappa / 2 * volume.square();
    }

    std::tuple<Tensor, Tensor> NeoHookean::constitutive_kernel(const Tensor &p_gradient, const Tensor &p_mu,
                                                               const Tensor &p_kappa, bool p_logarithmic,
                                                               const std::optional<Tensor> &p_determinant,
                                                               const std::optional<Tensor> &p_isochoric_scale,
                                                               const std::optional<Tensor> &p_inverse,
                                                               const std::optional<Tensor> &p_first_invariant)
    {
        auto extend = [](const Tensor &value) { return value.unsqueeze(-1).unsqueeze(-1); };
        TORCH_CHECK_VALUE(!p_determinant || (p_isochoric_scale && p_inverse && p_first_invariant),
                          "Precomputed J requires Jneg, invF and I1");
        const auto J = extend(p_determinant ? *p_determinant : p_gradient.det());
        const auto Jneg = p_determinant ? extend(*p_isochoric_scale) : J.pow(-2. / 3);
        const auto invF = p_determinant ? *p_inverse : p_gradient.inverse();
        const auto I1 =
            p_determinant ? extend(*p_first_invariant) : extend(p_gradient.square().sum({-1, -2})) * Jneg;
        const auto shear = p_mu.numel() == 1 ? p_mu.reshape({1, 1, 1, 1}) : extend(p_mu);
        const auto bulk = p_mu.numel() == 1 ? p_kappa.reshape({1, 1, 1, 1}) : extend(p_kappa);
        const auto scaled = shear * Jneg;
        const auto deviatoric = scaled * p_gradient.transpose(-1, -2);
        const auto trace_term = shear * I1 * invF;
        const auto volume = p_logarithmic ? bulk * J.log() * invF : bulk * J * (J - 1) * invF;
        const auto volume_derivative = p_logarithmic ? bulk * invF : bulk * J * (2 * J - 1) * invF;
        auto tangent = at::einsum("geij,gelk->geijkl",
                                  {-2. / 3 * deviatoric + volume_derivative + 2. / 9 * trace_term, invF}) +
                       at::einsum("geij,gekl->geijkl", {-2. / 3 * scaled * invF, p_gradient}) +
                       at::einsum("geik,gelj->geijkl", {trace_term / 3 - volume, invF});
        const auto eye = at::eye(3, p_gradient.options());
        tangent = tangent + scaled.unsqueeze(-1).unsqueeze(-1) * at::einsum("il,jk->ijkl", {eye, eye});
        return {deviatoric - trace_term / 3 + volume, tangent};
    }

} // namespace torchfea

namespace torchfea
{
    namespace
    {
        using namespace at::indexing;
        using Pair = std::tuple<Tensor, Tensor>;
        /// Looks up the relative precision of the tensor scalar type.
        ///
        /// @param[in] type Type.
        /// @return Relative precision of the tensor scalar type.
        double epsilon(at::ScalarType type)
        {
            return type == at::kDouble ? std::numeric_limits<double>::epsilon()
                                       : std::numeric_limits<float>::epsilon();
        }
        /// Looks up the smallest positive normal value of the tensor scalar type.
        ///
        /// @param[in] type Type.
        /// @return Smallest positive normal value of the tensor scalar type.
        double tiny(at::ScalarType type)
        {
            return type == at::kDouble ? std::numeric_limits<double>::min()
                                       : std::numeric_limits<float>::min();
        }
        /// Computes the eigenvalues of symmetric three-by-three tensors.
        ///
        /// @param[in] input Input.
        /// @return Eigenvalues of symmetric three-by-three tensors.
        Tensor symmetric_eigenvalues_3x3(const Tensor &input)
        {
            auto C = (0.5 * (input + input.transpose((-1), (-2))));
            auto dtype = C.scalar_type();
            auto eye = at::eye(3, C.options());
            auto trace = at::diagonal(C, 0, -2, -1).sum((-1));
            auto mean = (trace / 3.0);
            auto centered = (C - (mean.index({Ellipsis, None, None}) * eye));
            auto p = at::sqrt(((centered * centered).sum({(-1), (-2)}) / 6.0));
            auto scale = at::maximum(C.abs().amax({(-1), (-2)}), at::ones_like(mean));
            auto repeated = (p <= ((100.0 * epsilon(dtype)) * scale));
            auto p_safe = at::where(repeated, at::ones_like(p), p);
            auto b00 = centered.index({Ellipsis, 0, 0});
            auto b01 = centered.index({Ellipsis, 0, 1});
            auto b02 = centered.index({Ellipsis, 0, 2});
            auto b10 = centered.index({Ellipsis, 1, 0});
            auto b11 = centered.index({Ellipsis, 1, 1});
            auto b12 = centered.index({Ellipsis, 1, 2});
            auto b20 = centered.index({Ellipsis, 2, 0});
            auto b21 = centered.index({Ellipsis, 2, 1});
            auto b22 = centered.index({Ellipsis, 2, 2});
            auto determinant = (((b00 * ((b11 * b22) - (b12 * b21))) - (b01 * ((b10 * b22) - (b12 * b20)))) +
                                (b02 * ((b10 * b21) - (b11 * b20))));
            auto r = (determinant / (2.0 * at::pow(p_safe, 3)));
            auto phi = (at::acos(r.clamp((-1.0), 1.0)) / 3.0);
            auto roots = at::stack({(mean + ((2.0 * p) * at::cos(phi))),
                                    (mean + ((2.0 * p) * at::cos((phi + ((2.0 * std::numbers::pi) / 3.0))))),
                                    (mean + ((2.0 * p) * at::cos((phi + ((4.0 * std::numbers::pi) / 3.0)))))},
                                   (-1));
            roots = std::get<0>(at::sort(roots, (-1)));
            return at::where(repeated.index({Ellipsis, None}), mean.index({Ellipsis, None}).expand_as(roots),
                             roots);
        }
        /// Normalizes vectors along their component dimension.
        ///
        /// @param[in] vector Vector.
        /// @return Vectors along their component dimension.
        Tensor normalize_vector(const Tensor &vector)
        {
            auto minimum = tiny(vector.scalar_type());
            auto norm = at::sqrt((vector * vector).sum((-1), true));
            return (vector / norm.clamp_min(minimum));
        }
        /// Computes the eigenvalues and eigenvectors of symmetric three-by-three tensors.
        ///
        /// @param[in] input Input.
        /// @return Eigenvalues and eigenvectors of symmetric three-by-three tensors.
        Pair symmetric_eigensystem_3x3(const Tensor &input)
        {
            auto C = (0.5 * (input + input.transpose((-1), (-2))));
            auto eigenvalues = symmetric_eigenvalues_3x3(C);
            auto eye = at::eye(3, C.options());
            auto matrix = (C.unsqueeze((-3)) - (eigenvalues.index({Ellipsis, Slice(), None, None}) * eye));
            auto row0 = matrix.index({Ellipsis, 0, Slice()});
            auto row1 = matrix.index({Ellipsis, 1, Slice()});
            auto row2 = matrix.index({Ellipsis, 2, Slice()});
            auto candidates = at::stack(
                {at::cross(row0, row1, (-1)), at::cross(row0, row2, (-1)), at::cross(row1, row2, (-1))},
                (-2));
            auto candidate_norms = (candidates * candidates).sum((-1));
            auto best_candidate = candidate_norms.argmax((-1));
            auto gather_index =
                best_candidate.index({Ellipsis, None, None})
                    .expand({best_candidate.size(0), best_candidate.size(1), best_candidate.size(2), 1, 3});
            auto vectors = candidates.gather((-2), gather_index).squeeze((-2));
            vectors = normalize_vector(vectors);
            auto scale =
                at::maximum(C.abs().amax({(-1), (-2)}), at::ones_like(eigenvalues.index({Ellipsis, 0})));
            auto tolerance = ((100.0 * epsilon(C.scalar_type())) * scale);
            auto low_double =
                ((eigenvalues.index({Ellipsis, 1}) - eigenvalues.index({Ellipsis, 0})).abs() <= tolerance);
            auto high_double =
                ((eigenvalues.index({Ellipsis, 2}) - eigenvalues.index({Ellipsis, 1})).abs() <= tolerance);
            auto triple = (low_double & high_double);
            auto unique_high = vectors.index({Ellipsis, 2, Slice()});
            auto axis_high = unique_high.abs().argmin((-1));
            auto base_high = eye.index({axis_high});
            auto low_v0 = normalize_vector(at::cross(unique_high, base_high, (-1)));
            auto low_v1 = normalize_vector(at::cross(unique_high, low_v0, (-1)));
            auto low_basis = at::stack({low_v0, low_v1, unique_high}, (-1));
            auto unique_low = vectors.index({Ellipsis, 0, Slice()});
            auto axis_low = unique_low.abs().argmin((-1));
            auto base_low = eye.index({axis_low});
            auto high_v1 = normalize_vector(at::cross(unique_low, base_low, (-1)));
            auto high_v2 = normalize_vector(at::cross(unique_low, high_v1, (-1)));
            auto high_basis = at::stack({unique_low, high_v1, high_v2}, (-1));
            auto eigensystem = vectors.transpose((-1), (-2));
            eigensystem = at::where(low_double.index({Ellipsis, None, None}), low_basis, eigensystem);
            eigensystem = at::where(high_double.index({Ellipsis, None, None}), high_basis, eigensystem);
            eigensystem = at::where(triple.index({Ellipsis, None, None}), eye, eigensystem);
            return {eigenvalues, eigensystem};
        }
        /// Computes the principal-stretch terms used by the Ogden law.
        ///
        /// @param[in] alpha_parameter Ogden exponents in material order.
        /// @param[in] F Deformation gradient at each integration point.
        /// @param[in] J Determinant of the deformation gradient.
        /// @return Spectral factors for evaluating the Ogden stress and tangent.
        std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor> spectral_quantities(
            const Tensor &alpha_parameter, const Tensor &F, const Tensor &J)
        {
            auto C = at::matmul(F.transpose((-1), (-2)), F);
            auto [eigenvalues, eigenvectors] = symmetric_eigensystem_3x3(C);
            auto alpha = alpha_parameter.to(F.options());
            auto exponent = (alpha.reshape({1, 1, 1, (-1)}) / 2.0);
            auto powers = at::pow(eigenvalues.index({Ellipsis, None}), exponent);
            auto stretch_power_sum = powers.sum((-2));
            auto q = at::pow(J.index({Ellipsis, None}), ((-alpha.reshape({1, 1, (-1)})) / 3.0));
            auto h = (exponent * at::pow(eigenvalues.index({Ellipsis, None}), (exponent - 1.0)));
            h = h.permute({0, 1, 3, 2});
            auto H = at::einsum("geai,gemi,gebi->gemab", {eigenvectors, h, eigenvectors});
            return {C, eigenvalues, eigenvectors, stretch_power_sum, q, H};
        }
        /// Evaluates the spectral Ogden constitutive response.
        ///
        /// @param[in] F Deformation gradient at each integration point.
        /// @param[in] J Determinant of the deformation gradient.
        /// @param[in] invF Inverse deformation gradient.
        /// @param[in] mu_parameter Ogden shear coefficients in material order.
        /// @param[in] alpha_parameter Ogden exponents in material order.
        /// @param[in] kappa Bulk modulus of the material.
        /// @return Spectral Ogden constitutive response.
        Pair ogden_response(const Tensor &F, const Tensor &J, const Tensor &invF, const Tensor &mu_parameter,
                            const Tensor &alpha_parameter, const Tensor &kappa)
        {
            auto [C, eigenvalues, eigenvectors, stretch_power_sum, q, H] =
                spectral_quantities(alpha_parameter, F, J);
            auto Cinv = at::matmul(invF, invF.transpose((-1), (-2)));
            auto mu = mu_parameter.to(F.options());
            auto alpha = alpha_parameter.to(F.options());
            auto coefficients = ((2.0 * mu) / at::pow(alpha, 2));
            auto alpha_modes = alpha.reshape({1, 1, (-1), 1, 1});
            auto B_modes = (H - (((alpha_modes * stretch_power_sum.index({Ellipsis, Slice(), None, None})) *
                                  Cinv.index({Slice(), Slice(), None, Slice(), Slice()})) /
                                 6.0));
            auto A_modes =
                ((coefficients.reshape({1, 1, (-1), 1, 1}) * q.index({Ellipsis, Slice(), None, None})) *
                 B_modes);
            auto A = A_modes.sum((-3));
            auto J_C = ((0.5 * J.index({Ellipsis, None, None})) * Cinv);
            auto WJ = (kappa * (J - 1.0));
            A = (A + (WJ.index({Ellipsis, None, None}) * J_C));
            auto s = (2.0 * at::matmul(A, F.transpose((-1), (-2))));
            auto eye = at::eye(3, F.options());
            auto dC = (at::einsum("al,gekb->geklab", {eye, F}) + at::einsum("geka,bl->geklab", {F, eye}));
            auto dJ = (J.index({Ellipsis, None, None}) * invF.transpose((-1), (-2)));
            auto dCinv = (-at::einsum("geam,geklmn,genb->geklab", {Cinv, dC, Cinv}));
            auto eig_i = eigenvalues.index({Ellipsis, Slice(), None});
            auto eig_j = eigenvalues.index({Ellipsis, None, Slice()});
            auto eig_difference = (eig_i - eig_j);
            auto mode_p = (alpha / 2.0).reshape({1, 1, (-1), 1, 1});
            auto h_modes =
                ((alpha / 2.0).reshape({1, 1, 1, (-1)}) *
                 at::pow(eigenvalues.index({Ellipsis, None}), ((alpha / 2.0).reshape({1, 1, 1, (-1)}) - 1.0)))
                    .permute({0, 1, 3, 2});
            auto h_i = h_modes.index({Ellipsis, Slice(), None});
            auto h_j = h_modes.index({Ellipsis, None, Slice()});
            auto midpoint = (0.5 * (eig_i + eig_j));
            auto h_prime_midpoint =
                ((mode_p * (mode_p - 1.0)) *
                 at::pow(midpoint.index({Slice(), Slice(), None, Slice(), Slice()}), (mode_p - 2.0)));
            auto scale = at::maximum(eigenvalues.amax((-1)), at::ones_like(eigenvalues.index({Ellipsis, 0})));
            auto repeated = (eig_difference.abs() <=
                             ((100.0 * epsilon(F.scalar_type())) * scale.index({Ellipsis, None, None})));
            auto safe_difference = at::where(repeated, at::ones_like(eig_difference), eig_difference);
            auto divided_difference =
                at::where(repeated.index({Ellipsis, None, Slice(), Slice()}), h_prime_midpoint,
                          ((h_i - h_j) / safe_difference.index({Ellipsis, None, Slice(), Slice()})));
            auto dC_eigen = at::einsum("geai,geklab,gebj->geklij", {eigenvectors, dC, eigenvectors});
            auto dH_eigen = (divided_difference.index({Ellipsis, None, None, Slice(), Slice()}) *
                             dC_eigen.index({Slice(), Slice(), None, Ellipsis}));
            auto dH = at::einsum("geai,gemklij,gebj->gemklab", {eigenvectors, dH_eigen, eigenvectors});
            dH = dH.permute({0, 1, 3, 4, 2, 5, 6});
            auto dS = at::einsum("gemab,geklab->gemkl", {H, dC}).permute({0, 1, 3, 4, 2});
            auto dq = (((((-alpha.reshape({1, 1, (-1)})) / 3.0) * q.index({Ellipsis, None, None, Slice()})) *
                        dJ.index({Ellipsis, None})) /
                       J.index({Ellipsis, None, None, None}));
            auto alpha_derivative = alpha.reshape({1, 1, 1, 1, (-1), 1, 1});
            auto dB = (dH - ((alpha_derivative / 6.0) *
                             ((dS.index({Ellipsis, None, None}) *
                               Cinv.index({Slice(), Slice(), None, None, None, Slice(), Slice()})) +
                              (stretch_power_sum.index({Slice(), Slice(), None, None, Slice(), None, None}) *
                               dCinv.index({Slice(), Slice(), Slice(), Slice(), None, Slice(), Slice()})))));
            auto dA_iso = (coefficients.reshape({1, 1, 1, 1, (-1), 1, 1}) *
                           ((dq.index({Ellipsis, None, None}) *
                             B_modes.index({Slice(), Slice(), None, None, Slice(), Slice(), Slice()})) +
                            (q.index({Slice(), Slice(), None, None, Slice(), None, None}) * dB)))
                              .sum((-3));
            auto dJ_C = (((0.5 * dJ.index({Ellipsis, None, None})) *
                          Cinv.index({Ellipsis, None, None, Slice(), Slice()})) +
                         ((0.5 * J.index({Ellipsis, None, None, None, None})) * dCinv));
            auto dA = ((dA_iso + ((kappa.index({Ellipsis, None, None}) * dJ).index({Ellipsis, None, None}) *
                                  J_C.index({Ellipsis, None, None, Slice(), Slice()}))) +
                       (WJ.index({Ellipsis, None, None, None, None}) * dJ_C));
            auto dA_Ft = at::einsum("geklab,geib->geklai", {dA, F});
            dA_Ft = dA_Ft.permute({0, 1, 4, 5, 2, 3});
            auto direct = at::einsum("geab,bl,ik->geaikl", {A, eye, eye});
            auto C_tangent = (2.0 * (dA_Ft + direct));
            return {s, C_tangent};
        }
        /// Evaluates the Ogden energy density from principal stretches.
        ///
        /// @param[in] F Deformation gradient at each integration point.
        /// @param[in] J Determinant of the deformation gradient.
        /// @param[in] mu_parameter Ogden shear coefficients in material order.
        /// @param[in] alpha_parameter Ogden exponents in material order.
        /// @param[in] kappa_parameter Bulk modulus controlling the volumetric response.
        /// @return Ogden energy density from principal stretches.
        Tensor ogden_energy(const Tensor &F, const Tensor &J, const Tensor &mu_parameter,
                            const Tensor &alpha_parameter, const Tensor &p_kappa)
        {
            auto C = at::matmul(F.transpose((-1), (-2)), F);
            auto eigenvalues = symmetric_eigenvalues_3x3(C);
            auto alpha = alpha_parameter.to(F.options());
            auto exponent = (alpha.reshape({1, 1, 1, (-1)}) / 2.0);
            auto stretch_power_sum = at::pow(eigenvalues.index({Ellipsis, None}), exponent).sum((-2));
            auto q = at::pow(J.index({Ellipsis, None}), ((-alpha.reshape({1, 1, (-1)})) / 3.0));
            auto mu = mu_parameter.to(F.options());
            auto coefficients = ((2.0 * mu) / at::pow(alpha, 2));
            return ((coefficients.reshape({1, 1, (-1)}) * ((q * stretch_power_sum) - 3.0)).sum((-1)) +
                    ((0.5 * p_kappa) * at::pow((J - 1.0), 2)));
        }
    } // namespace

    Tensor _InvariantHyperelastic::strain_energy_density_C3(const Tensor &p_gradient,
                                                     const std::optional<Tensor> &p_determinant) const
    {
        return energy_field(m_parameters, p_gradient, p_determinant);
    }

    Pair _InvariantHyperelastic::material_Constitutive_C3(const Tensor &p_gradient, const std::optional<Tensor> &p_determinant,
                                         const std::optional<Tensor> &p_inverse) const
    {
        return constitutive_field(m_parameters, p_gradient, p_determinant, p_inverse);
    }

    MaterialResponse _InvariantHyperelastic::evaluate_field(const Tensor &p_gradient, at::TensorList p_parameters,
                                                        bool p_derivatives, bool p_tangent) const
    {
        MaterialResponse response;
        response.m_energy_density = energy_field(p_parameters, p_gradient, {});
        if (p_derivatives)
        {
            auto [stress, tangent] = constitutive_field(p_parameters, p_gradient, {}, {});
            response.m_stress = std::move(stress);
            if (p_tangent)
                response.m_elasticity = tangent.transpose(-2, -1).contiguous();
        }
        return response;
    }

    _InvariantHyperelastic::InvariantDerivatives _InvariantHyperelastic::_energy_derivatives(
        at::TensorList, const Tensor &, const Tensor &, const Tensor &) const
    {
        throw std::logic_error("Invariant derivatives are not implemented for this material");
    }

    Tensor _InvariantHyperelastic::energy_field(at::TensorList p_parameters, const Tensor &p_gradient,
                            const std::optional<Tensor> &p_determinant) const
    {
        const auto J = p_determinant ? *p_determinant : p_gradient.det();
        auto C = at::matmul(p_gradient.transpose((-1), (-2)), p_gradient);
        auto trace_C = at::diagonal(C, 0, -2, -1).sum((-1));
        auto I2_C = (0.5 * (at::pow(trace_C, 2) - at::einsum("...ij,...ji->...", {C, C})));
        auto I1bar = (trace_C * at::pow(J, -0.6666666666666666));
        auto I2bar = (I2_C * at::pow(J, -1.3333333333333333));
        return _energy_derivatives(p_parameters, I1bar, I2bar, J).m_energy;
    }
    Pair _InvariantHyperelastic::constitutive_field(at::TensorList p_parameters, const Tensor &p_gradient,
                                const std::optional<Tensor> &p_determinant, const std::optional<Tensor> &p_inverse) const
    {
        const auto J = p_determinant ? *p_determinant : p_gradient.det();
        const auto invF = p_inverse ? *p_inverse : p_gradient.inverse();
        auto C = at::matmul(p_gradient.transpose((-1), (-2)), p_gradient);
        auto Cinv = at::matmul(invF, invF.transpose((-1), (-2)));
        auto trace_C = at::diagonal(C, 0, -2, -1).sum((-1));
        auto I2_C = (0.5 * (at::pow(trace_C, 2) - at::einsum("...ij,...ji->...", {C, C})));
        auto q = at::pow(J, -0.6666666666666666);
        auto q2 = at::pow(q, 2);
        auto I1bar = (trace_C * q);
        auto I2bar = (I2_C * q2);
        auto [W, W1, W2, WJ, W11, W12, W22, W1J, W2J, WJJ] = _energy_derivatives(p_parameters, I1bar, I2bar, J);
        auto eye = at::eye(3, p_gradient.options());
        auto eye22 = eye.reshape({1, 1, 3, 3});
        auto I1_C = (q.index({Ellipsis, None, None}) *
                     (eye22 - ((trace_C.index({Ellipsis, None, None}) * Cinv) / 3.0)));
        auto I2_C_tensor = (q2.index({Ellipsis, None, None}) *
                            (((trace_C.index({Ellipsis, None, None}) * eye22) - C) -
                             (((2.0 * I2_C.index({Ellipsis, None, None})) * Cinv) / 3.0)));
        auto J_C = ((0.5 * J.index({Ellipsis, None, None})) * Cinv);
        auto A =
            (((W1.index({Ellipsis, None, None}) * I1_C) + (W2.index({Ellipsis, None, None}) * I2_C_tensor)) +
             (WJ.index({Ellipsis, None, None}) * J_C));
        auto s = (2.0 * at::matmul(A, p_gradient.transpose((-1), (-2))));
        auto dC = (at::einsum("al,gekb->geklab", {eye, p_gradient}) + at::einsum("geka,bl->geklab", {p_gradient, eye}));
        auto dJ = (J.index({Ellipsis, None, None}) * invF.transpose((-1), (-2)));
        auto dtrace_C = at::diagonal(dC, 0, -2, -1).sum((-1));
        auto dI2_C =
            at::einsum("geab,geklab->gekl", {((trace_C.index({Ellipsis, None, None}) * eye22) - C), dC});
        auto dq = (((-0.6666666666666666 * q.index({Ellipsis, None, None})) * dJ) /
                   J.index({Ellipsis, None, None}));
        auto dq2 = (((-1.3333333333333333 * q2.index({Ellipsis, None, None})) * dJ) /
                    J.index({Ellipsis, None, None}));
        auto dI1bar =
            ((q.index({Ellipsis, None, None}) * dtrace_C) + (trace_C.index({Ellipsis, None, None}) * dq));
        auto dI2bar =
            ((q2.index({Ellipsis, None, None}) * dI2_C) + (I2_C.index({Ellipsis, None, None}) * dq2));
        auto dCinv = (-at::einsum("geam,geklmn,genb->geklab", {Cinv, dC, Cinv}));
        auto eye_kl = eye.reshape({1, 1, 1, 1, 3, 3});
        auto Cinv_kl = Cinv.index({Ellipsis, None, None, Slice(), Slice()});
        auto dI1_C = ((dq.index({Ellipsis, None, None}) *
                       (eye22 - ((trace_C.index({Ellipsis, None, None}) * Cinv) / 3.0))
                           .index({Ellipsis, None, None, Slice(), Slice()})) +
                      (q.index({Ellipsis, None, None, None, None}) *
                       ((((-dtrace_C.index({Ellipsis, None, None})) * Cinv_kl) / 3.0) -
                        ((trace_C.index({Ellipsis, None, None, None, None}) * dCinv) / 3.0))));
        auto dI2_C_tensor = ((dq2.index({Ellipsis, None, None}) *
                              (((trace_C.index({Ellipsis, None, None}) * eye22) - C) -
                               (((2.0 * I2_C.index({Ellipsis, None, None})) * Cinv) / 3.0))
                                  .index({Ellipsis, None, None, Slice(), Slice()})) +
                             (q2.index({Ellipsis, None, None, None, None}) *
                              ((((dtrace_C.index({Ellipsis, None, None}) * eye_kl) - dC) -
                                (((2.0 * dI2_C.index({Ellipsis, None, None})) * Cinv_kl) / 3.0)) -
                               (((2.0 * I2_C.index({Ellipsis, None, None, None, None})) * dCinv) / 3.0))));
        auto dJ_C = (((0.5 * dJ.index({Ellipsis, None, None})) *
                      Cinv.index({Ellipsis, None, None, Slice(), Slice()})) +
                     ((0.5 * J.index({Ellipsis, None, None, None, None})) * dCinv));
        auto dW1 =
            (((W11.index({Ellipsis, None, None}) * dI1bar) + (W12.index({Ellipsis, None, None}) * dI2bar)) +
             (W1J.index({Ellipsis, None, None}) * dJ));
        auto dW2 =
            (((W12.index({Ellipsis, None, None}) * dI1bar) + (W22.index({Ellipsis, None, None}) * dI2bar)) +
             (W2J.index({Ellipsis, None, None}) * dJ));
        auto dWJ =
            (((W1J.index({Ellipsis, None, None}) * dI1bar) + (W2J.index({Ellipsis, None, None}) * dI2bar)) +
             (WJJ.index({Ellipsis, None, None}) * dJ));
        auto dA =
            ((((((dW1.index({Ellipsis, None, None}) * I1_C.index({Ellipsis, None, None, Slice(), Slice()})) +
                 (W1.index({Ellipsis, None, None, None, None}) * dI1_C)) +
                (dW2.index({Ellipsis, None, None}) *
                 I2_C_tensor.index({Ellipsis, None, None, Slice(), Slice()}))) +
               (W2.index({Ellipsis, None, None, None, None}) * dI2_C_tensor)) +
              (dWJ.index({Ellipsis, None, None}) * J_C.index({Ellipsis, None, None, Slice(), Slice()}))) +
             (WJ.index({Ellipsis, None, None, None, None}) * dJ_C));
        auto dA_Ft = at::einsum("geklab,geib->geklai", {dA, p_gradient});
        dA_Ft = dA_Ft.permute({0, 1, 4, 5, 2, 3});
        auto direct = at::einsum("geab,bl,ik->geaikl", {A, eye, eye});
        auto C_tangent = (2.0 * (dA_Ft + direct));
        return {s, C_tangent};
    }

    MooneyRivlin::MooneyRivlin(const Tensor &p_c10, const Tensor &p_c01, const Tensor &p_kappa)
        : _InvariantHyperelastic({p_c10, p_c01, p_kappa}) {}

    _InvariantHyperelastic::InvariantDerivatives MooneyRivlin::_energy_derivatives(
        at::TensorList p_parameters, const Tensor &p_first, const Tensor &p_second, const Tensor &p_volume) const
    {
        auto c10 = parameter_field(p_parameters[0], p_first);
        auto c01 = parameter_field(p_parameters[1], p_first);
        auto kappa = parameter_field(p_parameters[2], p_first);
        auto zero = at::zeros_like(p_first);
        return {(((c10 * (p_first - 3.0)) + (c01 * (p_second - 3.0))) +
                 ((0.5 * kappa) * at::pow((p_volume - 1.0), 2))),
                c10,
                c01,
                (kappa * (p_volume - 1.0)),
                zero,
                zero,
                zero,
                zero,
                zero,
                kappa};
    }

    Yeoh::Yeoh(const Tensor &p_c1, const Tensor &p_c2, const Tensor &p_c3, const Tensor &p_kappa)
        : _InvariantHyperelastic({p_c1, p_c2, p_c3, p_kappa}) {}

    _InvariantHyperelastic::InvariantDerivatives Yeoh::_energy_derivatives(
        at::TensorList p_parameters, const Tensor &p_first, const Tensor &, const Tensor &p_volume) const
    {
        auto c1 = parameter_field(p_parameters[0], p_first);
        auto c2 = parameter_field(p_parameters[1], p_first);
        auto c3 = parameter_field(p_parameters[2], p_first);
        auto kappa = parameter_field(p_parameters[3], p_first);
        auto x = (p_first - 3.0);
        auto zero = at::zeros_like(p_first);
        return {((((c1 * x) + (c2 * at::pow(x, 2))) + (c3 * at::pow(x, 3))) +
                 ((0.5 * kappa) * at::pow((p_volume - 1.0), 2))),
                ((c1 + ((2.0 * c2) * x)) + ((3.0 * c3) * at::pow(x, 2))),
                zero,
                (kappa * (p_volume - 1.0)),
                ((2.0 * c2) + ((6.0 * c3) * x)),
                zero,
                zero,
                zero,
                zero,
                kappa};
    }

    Gent::Gent(const Tensor &p_mu, const Tensor &p_limit, const Tensor &p_kappa)
        : _InvariantHyperelastic({p_mu, p_limit, p_kappa}) {}

    _InvariantHyperelastic::InvariantDerivatives Gent::_energy_derivatives(
        at::TensorList p_parameters, const Tensor &p_first, const Tensor &, const Tensor &p_volume) const
    {
        auto mu = parameter_field(p_parameters[0], p_first);
        auto Jm = parameter_field(p_parameters[1], p_first);
        auto kappa = parameter_field(p_parameters[2], p_first);
        auto x = (p_first - 3.0);
        auto remaining = (1.0 - (x / Jm));
        auto zero = at::zeros_like(p_first);
        return {
            (((((-0.5) * mu) * Jm) * at::log(remaining)) + ((0.5 * kappa) * at::pow((p_volume - 1.0), 2))),
            ((0.5 * mu) / remaining),
            zero,
            (kappa * (p_volume - 1.0)),
            ((0.5 * mu) / (Jm * at::pow(remaining, 2))),
            zero,
            zero,
            zero,
            zero,
            kappa};
    }

    ArrudaBoyce::ArrudaBoyce(const Tensor &p_mu, const Tensor &p_chain_segments, const Tensor &p_kappa)
        : _InvariantHyperelastic({p_mu, p_chain_segments, p_kappa}) {}

    _InvariantHyperelastic::InvariantDerivatives ArrudaBoyce::_energy_derivatives(
        at::TensorList p_parameters, const Tensor &p_first, const Tensor &, const Tensor &p_volume) const
    {
        auto mu = parameter_field(p_parameters[0], p_first);
        auto N = parameter_field(p_parameters[1], p_first);
        auto kappa = parameter_field(p_parameters[2], p_first);
        const double c1 = 0.5;
        auto c2 = 1.0 / (20 * N);
        auto c3 = 11.0 / (1050 * at::pow(N, 2));
        auto c4 = 19.0 / (7000 * at::pow(N, 3));
        auto c5 = 519.0 / (673750 * at::pow(N, 4));
        auto zero = at::zeros_like(p_first);
        return {((mu * (((((c1 * (p_first - 3.0)) + (c2 * (at::pow(p_first, 2) - 9.0))) +
                          (c3 * (at::pow(p_first, 3) - 27.0))) +
                         (c4 * (at::pow(p_first, 4) - 81.0))) +
                        (c5 * (at::pow(p_first, 5) - 243.0)))) +
                 ((0.5 * kappa) * at::pow((p_volume - 1.0), 2))),
                (mu * ((((c1 + ((2.0 * c2) * p_first)) + ((3.0 * c3) * at::pow(p_first, 2))) +
                        ((4.0 * c4) * at::pow(p_first, 3))) +
                       ((5.0 * c5) * at::pow(p_first, 4)))),
                zero,
                (kappa * (p_volume - 1.0)),
                (mu * ((((2.0 * c2) + ((6.0 * c3) * p_first)) + ((12.0 * c4) * at::pow(p_first, 2))) +
                       ((20.0 * c5) * at::pow(p_first, 3)))),
                zero,
                zero,
                zero,
                zero,
                kappa};
    }

    Ogden::Ogden(const Tensor &p_mu, const Tensor &p_alpha, const Tensor &p_kappa)
        : _InvariantHyperelastic({p_mu, p_alpha, p_kappa}) {}

    bool Ogden::coefficient_list(size_t p_index) const
    {
        return p_index < 2;
    }

    Tensor Ogden::energy_field(at::TensorList p_parameters, const Tensor &p_gradient,
                               const std::optional<Tensor> &p_determinant) const
    {
        const auto determinant = p_determinant ? *p_determinant : p_gradient.det();
        return ogden_energy(p_gradient, determinant, p_parameters[0], p_parameters[1],
                            parameter_field(p_parameters[2], p_gradient));
    }

    Pair Ogden::constitutive_field(at::TensorList p_parameters, const Tensor &p_gradient,
                                   const std::optional<Tensor> &p_determinant,
                                   const std::optional<Tensor> &p_inverse) const
    {
        const auto determinant = p_determinant ? *p_determinant : p_gradient.det();
        const auto inverse = p_inverse ? *p_inverse : p_gradient.inverse();
        return ogden_response(p_gradient, determinant, inverse, p_parameters[0], p_parameters[1],
                              parameter_field(p_parameters[2], p_gradient));
    }

    std::unique_ptr<_InvariantHyperelastic> make_isotropic_material(IsotropicLaw p_law, at::TensorList p_parameters)
    {
        TORCH_CHECK_VALUE(p_parameters.size() == (p_law == IsotropicLaw::Yeoh ? 4 : 3),
                          "Wrong number of material parameters");
        switch (p_law)
        {
        case IsotropicLaw::MooneyRivlin:
            return std::make_unique<MooneyRivlin>(p_parameters[0], p_parameters[1], p_parameters[2]);
        case IsotropicLaw::Yeoh:
            return std::make_unique<Yeoh>(p_parameters[0], p_parameters[1], p_parameters[2], p_parameters[3]);
        case IsotropicLaw::Gent:
            return std::make_unique<Gent>(p_parameters[0], p_parameters[1], p_parameters[2]);
        case IsotropicLaw::ArrudaBoyce:
            return std::make_unique<ArrudaBoyce>(p_parameters[0], p_parameters[1], p_parameters[2]);
        case IsotropicLaw::Ogden:
            return std::make_unique<Ogden>(p_parameters[0], p_parameters[1], p_parameters[2]);
        }
        throw std::invalid_argument("Unknown isotropic material law");
    }
} // namespace torchfea
