#include "part/elements/materials/invariant_hyperelastic.h"

namespace torchfea
{
    namespace
    {
        /// @param[in] p_field Integration-point scalar or matrix field.
        /// @return View with two trailing singleton axes for matrix broadcasting.
        torch::Tensor matrix(const torch::Tensor &p_field)
        {
            return p_field.unsqueeze(-1).unsqueeze(-1);
        }

        /// @param[in] p_left Matrix field [e,q,i,j].
        /// @param[in] p_right Matrix field [e,q,k,l].
        /// @return Integration-point outer products [e,q,i,j,k,l].
        torch::Tensor matrix_outer(const torch::Tensor &p_left, const torch::Tensor &p_right)
        {
            return torch::einsum("eqij,eqkl->eqijkl", {p_left, p_right});
        }
    }

    torch::Tensor InvariantHyperelastic::strain_energy_density_C3(const torch::Tensor &p_F) const
    {
        const auto J = p_F.det();
        const auto q = J.pow(-2. / 3.);
        const auto I1 = p_F.square().sum({-1, -2}) * q;
        torch::Tensor I2;
        if (this->m_second)
        {
            const auto C = p_F.transpose(-1, -2).matmul(p_F);
            I2 = .5 * (I1.square() - q.square() * C.square().sum({-1, -2}));
        }
        const auto volume = this->m_volume_type == InvariantHyperelastic::Volume::abaqus_arruda
                                ? .5 * (J.square() - 1.) - J.log()
                            : this->m_volume_type == InvariantHyperelastic::Volume::logarithmic ? J.log().square()
                                                                                                : (J - 1.).square();
        return this->_derivatives(I1, I2).m_energy + .5 * MaterialsBase::_field(this->m_kappa, J) * volume;
    }

    std::pair<torch::Tensor, torch::Tensor> InvariantHyperelastic::material_Constitutive_C3(const torch::Tensor &p_F,
                                                                                            const bool p_tangent) const
    {
        const auto J = p_F.det();
        const auto A = p_F.inverse().transpose(-1, -2);
        const auto q = J.pow(-2. / 3.);
        const auto trace = p_F.square().sum({-1, -2});
        const auto I1 = q * trace;
        const auto g1 = 2. * matrix(q) * p_F - (2. / 3.) * matrix(I1) * A;
        torch::Tensor C, I2, g2, q_squared;
        if (this->m_second)
        {
            C = p_F.transpose(-1, -2).matmul(p_F);
            q_squared = q.square();
            I2 = .5 * (I1.square() - q_squared * C.square().sum({-1, -2}));
            g2 = 2. * matrix(q_squared) * (matrix(trace) * p_F - p_F.matmul(C)) - (4. / 3.) * matrix(I2) * A;
        }
        const auto w = this->_derivatives(I1, I2);
        const auto kappa = MaterialsBase::_field(this->m_kappa, J);
        const auto v =
            kappa * (this->m_volume_type == InvariantHyperelastic::Volume::abaqus_arruda ? .5 * (J.square() - 1.)
                     : this->m_volume_type == InvariantHyperelastic::Volume::logarithmic ? J.log()
                                                                                         : J * (J - 1.));
        auto stress = matrix(w.m_w1) * g1 + matrix(v) * A;
        if (this->m_second)
        {
            stress = stress + matrix(w.m_w2) * g2;
        }
        if (!p_tangent)
        {
            return {stress, {}};
        }

        // For I = J^(-b) X, dI/dF = J^(-b) dX/dF - b I F^(-T).
        const auto eye = torch::eye(3, p_F.options());
        const auto identity = torch::einsum("ik,jl->ijkl", {eye, eye});
        const auto crossed = torch::einsum("eqil,eqkj->eqijkl", {A, A});
        const auto dv = this->m_volume_type == InvariantHyperelastic::Volume::abaqus_arruda ? kappa * J.square()
                        : this->m_volume_type == InvariantHyperelastic::Volume::logarithmic ? kappa
                                                                                            : kappa * J * (2. * J - 1.);
        const auto AA = matrix_outer(A, A);
        auto tangent = matrix(matrix(dv)) * AA - matrix(matrix(v)) * crossed;
        /// Adds one modified invariant's contribution to the constitutive tangent.
        /// @param[in] p_b Exponent of the inverse volume ratio.
        /// @param[in] p_w Energy derivative with respect to the modified invariant.
        /// @param[in] p_I Modified invariant values.
        /// @param[in] p_g Modified invariant gradients with respect to F.
        /// @param[in] p_scaled_hessian Hessian of the original invariant scaled by the volume ratio.
        const auto add_invariant = [&](const double p_b, const torch::Tensor &p_w, const torch::Tensor &p_I,
                                       const torch::Tensor &p_g, const torch::Tensor &p_scaled_hessian)
        {
            const auto hessian = p_scaled_hessian - p_b * (matrix_outer(A, p_g) + matrix_outer(p_g, A)) +
                                 matrix(matrix(p_b * p_I)) * (crossed - p_b * AA);
            tangent = tangent + matrix(matrix(p_w)) * hessian;
        };
        add_invariant(2. / 3., w.m_w1, I1, g1, 2. * matrix(matrix(q)) * identity);
        if (w.m_w11.defined())
        {
            tangent = tangent + matrix(matrix(w.m_w11)) * matrix_outer(g1, g1);
        }
        if (this->m_second)
        {
            const auto B = p_F.matmul(p_F.transpose(-1, -2));
            const auto H2 =
                2. * (2. * matrix_outer(p_F, p_F) + matrix(matrix(trace)) * identity -
                      torch::einsum("ik,eqlj->eqijkl", {eye, C}) - torch::einsum("eqil,eqkj->eqijkl", {p_F, p_F}) -
                      torch::einsum("eqik,jl->eqijkl", {B, eye}));
            add_invariant(4. / 3., w.m_w2, I2, g2, matrix(matrix(q_squared)) * H2);
        }
        return {stress, tangent};
    }
} // namespace torchfea
