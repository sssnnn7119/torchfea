#include "model/elements/materials/isotropic.h"
#include <limits>
#include <numbers>

namespace torchfea
{
    namespace
    {
        using namespace at::indexing;
        using Pair = std::tuple<Tensor, Tensor>;
        using Derivatives =
            std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor>;
        /// Broadcasts a material coefficient to the deformation-gradient batch.
        ///
        /// @param[in] value Value.
        /// @param[in] F Deformation gradient at each integration point.
        /// @return Field.
        Tensor field(const Tensor &value, const Tensor &F)
        {
            const auto p = value.to(F.options());
            const auto g = F.size(0), e = F.size(1);
            if (p.numel() == 1)
                return p.reshape({1, 1}).expand({g, e});
            if (p.dim() == 1 && p.numel() == g)
                return p.reshape({g, 1}).expand({g, e});
            if (p.dim() == 1 && p.numel() == e)
                return p.reshape({1, e}).expand({g, e});
            TORCH_CHECK_VALUE(p.dim() == 2 && p.size(0) == g && p.size(1) == e,
                              "Cannot broadcast parameter to deformation field");
            return p;
        }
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
        // W and its analytical first and second derivatives in the order (I1bar, I2bar, J).
        /// Differentiates the strain energy with respect to the modified invariants.
        ///
        /// @param[in] law Selected isotropic constitutive law.
        /// @param[in] parameters Parameters in the order required by the constitutive law.
        /// @param[in] I1bar First modified invariant.
        /// @param[in] I2bar Second modified invariant.
        /// @param[in] J Determinant of the deformation gradient.
        /// @return Energy density and derivatives with respect to the modified invariants and volume.
        Derivatives derivatives(IsotropicLaw law, at::TensorList parameters, const Tensor &I1bar,
                                const Tensor &I2bar, const Tensor &J)
        {
            switch (law)
            {
            case IsotropicLaw::MooneyRivlin: {
                auto c10 = field(parameters[0], I1bar);
                auto c01 = field(parameters[1], I1bar);
                auto kappa = field(parameters[2], I1bar);
                auto zero = at::zeros_like(I1bar);
                return {(((c10 * (I1bar - 3.0)) + (c01 * (I2bar - 3.0))) +
                         ((0.5 * kappa) * at::pow((J - 1.0), 2))),
                        c10,
                        c01,
                        (kappa * (J - 1.0)),
                        zero,
                        zero,
                        zero,
                        zero,
                        zero,
                        kappa};
            }
            case IsotropicLaw::Yeoh: {
                auto c1 = field(parameters[0], I1bar);
                auto c2 = field(parameters[1], I1bar);
                auto c3 = field(parameters[2], I1bar);
                auto kappa = field(parameters[3], I1bar);
                auto x = (I1bar - 3.0);
                auto zero = at::zeros_like(I1bar);
                return {((((c1 * x) + (c2 * at::pow(x, 2))) + (c3 * at::pow(x, 3))) +
                         ((0.5 * kappa) * at::pow((J - 1.0), 2))),
                        ((c1 + ((2.0 * c2) * x)) + ((3.0 * c3) * at::pow(x, 2))),
                        zero,
                        (kappa * (J - 1.0)),
                        ((2.0 * c2) + ((6.0 * c3) * x)),
                        zero,
                        zero,
                        zero,
                        zero,
                        kappa};
            }
            case IsotropicLaw::Gent: {
                auto mu = field(parameters[0], I1bar);
                auto Jm = field(parameters[1], I1bar);
                auto kappa = field(parameters[2], I1bar);
                auto x = (I1bar - 3.0);
                auto remaining = (1.0 - (x / Jm));
                auto zero = at::zeros_like(I1bar);
                return {
                    (((((-0.5) * mu) * Jm) * at::log(remaining)) + ((0.5 * kappa) * at::pow((J - 1.0), 2))),
                    ((0.5 * mu) / remaining),
                    zero,
                    (kappa * (J - 1.0)),
                    ((0.5 * mu) / (Jm * at::pow(remaining, 2))),
                    zero,
                    zero,
                    zero,
                    zero,
                    kappa};
            }
            case IsotropicLaw::ArrudaBoyce: {
                auto mu = field(parameters[0], I1bar);
                auto N = field(parameters[1], I1bar);
                auto kappa = field(parameters[2], I1bar);
                const double c1 = 0.5;
                auto c2 = 1.0 / (20 * N);
                auto c3 = 11.0 / (1050 * at::pow(N, 2));
                auto c4 = 19.0 / (7000 * at::pow(N, 3));
                auto c5 = 519.0 / (673750 * at::pow(N, 4));
                auto zero = at::zeros_like(I1bar);
                return {((mu * (((((c1 * (I1bar - 3.0)) + (c2 * (at::pow(I1bar, 2) - 9.0))) +
                                  (c3 * (at::pow(I1bar, 3) - 27.0))) +
                                 (c4 * (at::pow(I1bar, 4) - 81.0))) +
                                (c5 * (at::pow(I1bar, 5) - 243.0)))) +
                         ((0.5 * kappa) * at::pow((J - 1.0), 2))),
                        (mu * ((((c1 + ((2.0 * c2) * I1bar)) + ((3.0 * c3) * at::pow(I1bar, 2))) +
                                ((4.0 * c4) * at::pow(I1bar, 3))) +
                               ((5.0 * c5) * at::pow(I1bar, 4)))),
                        zero,
                        (kappa * (J - 1.0)),
                        (mu * ((((2.0 * c2) + ((6.0 * c3) * I1bar)) + ((12.0 * c4) * at::pow(I1bar, 2))) +
                               ((20.0 * c5) * at::pow(I1bar, 3)))),
                        zero,
                        zero,
                        zero,
                        zero,
                        kappa};
            }
            default:
                throw std::invalid_argument("Expected an invariant-based material");
            }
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
                            const Tensor &alpha_parameter, const Tensor &kappa_parameter)
        {
            auto C = at::matmul(F.transpose((-1), (-2)), F);
            auto eigenvalues = symmetric_eigenvalues_3x3(C);
            auto alpha = alpha_parameter.to(F.options());
            auto exponent = (alpha.reshape({1, 1, 1, (-1)}) / 2.0);
            auto stretch_power_sum = at::pow(eigenvalues.index({Ellipsis, None}), exponent).sum((-2));
            auto q = at::pow(J.index({Ellipsis, None}), ((-alpha.reshape({1, 1, (-1)})) / 3.0));
            auto mu = mu_parameter.to(F.options());
            auto coefficients = ((2.0 * mu) / at::pow(alpha, 2));
            auto kappa = field(kappa_parameter, F);
            return ((coefficients.reshape({1, 1, (-1)}) * ((q * stretch_power_sum) - 3.0)).sum((-1)) +
                    ((0.5 * kappa) * at::pow((J - 1.0), 2)));
        }
    } // namespace
    Tensor isotropic_energy(IsotropicLaw law, at::TensorList parameters, const Tensor &F,
                            const std::optional<Tensor> &det)
    {
        const auto J = det ? *det : F.det();
        if (law == IsotropicLaw::Ogden)
            return ogden_energy(F, J, parameters[0], parameters[1], parameters[2]);
        auto C = at::matmul(F.transpose((-1), (-2)), F);
        auto trace_C = at::diagonal(C, 0, -2, -1).sum((-1));
        auto I2_C = (0.5 * (at::pow(trace_C, 2) - at::einsum("...ij,...ji->...", {C, C})));
        auto I1bar = (trace_C * at::pow(J, -0.6666666666666666));
        auto I2bar = (I2_C * at::pow(J, -1.3333333333333333));
        return std::get<0>(derivatives(law, parameters, I1bar, I2bar, J));
    }
    Pair isotropic_constitutive(IsotropicLaw law, at::TensorList parameters, const Tensor &F,
                                const std::optional<Tensor> &det, const std::optional<Tensor> &inverse)
    {
        const auto J = det ? *det : F.det();
        const auto invF = inverse ? *inverse : F.inverse();
        if (law == IsotropicLaw::Ogden)
            return ogden_response(F, J, invF, parameters[0], parameters[1], field(parameters[2], F));
        auto C = at::matmul(F.transpose((-1), (-2)), F);
        auto Cinv = at::matmul(invF, invF.transpose((-1), (-2)));
        auto trace_C = at::diagonal(C, 0, -2, -1).sum((-1));
        auto I2_C = (0.5 * (at::pow(trace_C, 2) - at::einsum("...ij,...ji->...", {C, C})));
        auto q = at::pow(J, -0.6666666666666666);
        auto q2 = at::pow(q, 2);
        auto I1bar = (trace_C * q);
        auto I2bar = (I2_C * q2);
        auto [W, W1, W2, WJ, W11, W12, W22, W1J, W2J, WJJ] = derivatives(law, parameters, I1bar, I2bar, J);
        auto eye = at::eye(3, F.options());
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
        auto s = (2.0 * at::matmul(A, F.transpose((-1), (-2))));
        auto dC = (at::einsum("al,gekb->geklab", {eye, F}) + at::einsum("geka,bl->geklab", {F, eye}));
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
        auto dA_Ft = at::einsum("geklab,geib->geklai", {dA, F});
        dA_Ft = dA_Ft.permute({0, 1, 4, 5, 2, 3});
        auto direct = at::einsum("geab,bl,ik->geaikl", {A, eye, eye});
        auto C_tangent = (2.0 * (dA_Ft + direct));
        return {s, C_tangent};
    }
} // namespace torchfea
