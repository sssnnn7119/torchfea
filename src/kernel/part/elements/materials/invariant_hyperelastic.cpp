#include "part/elements/materials/invariant_hyperelastic.h"

namespace torchfea
{
    namespace
    {
        torch::Tensor matrix(const torch::Tensor &p_field)
        {
            return p_field.unsqueeze(-1).unsqueeze(-1);
        }

        torch::Tensor matrix_outer(const torch::Tensor &p_left, const torch::Tensor &p_right)
        {
            return torch::einsum("eqij,eqkl->eqijkl", {p_left, p_right});
        }
    }

    InvariantHyperelasticRuntime::InvariantHyperelasticRuntime(const torch::Tensor &p_kappa,
                                                               const torch::Device p_device,
                                                               const Volume p_volume, const bool p_second)
        : m_kappa(p_kappa.to(p_device).clone()), m_volume(p_volume), m_second(p_second)
    {
        TORCH_CHECK(this->m_kappa.is_floating_point(), "Bulk modulus must be floating point.");
        this->m_device = this->m_kappa.device();
    }

    torch::Tensor InvariantHyperelasticRuntime::strain_energy_density_C3(const torch::Tensor &p_F) const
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
        const auto volume = this->m_volume == Volume::abaqus_arruda ? .5 * (J.square() - 1.) - J.log()
                          : this->m_volume == Volume::logarithmic ? J.log().square() : (J - 1.).square();
        return this->_derivatives(I1, I2).m_energy + .5 * this->_field(this->m_kappa, J) * volume;
    }

    std::pair<torch::Tensor, torch::Tensor> InvariantHyperelasticRuntime::material_Constitutive_C3(
        const torch::Tensor &p_F, const bool p_tangent) const
    {
        const auto J = p_F.det();
        const auto A = p_F.inverse().transpose(-1, -2);
        const auto q = J.pow(-2. / 3.);
        const auto trace = p_F.square().sum({-1, -2});
        const auto I1 = q * trace;
        const auto g1 = 2. * matrix(q) * p_F - (2. / 3.) * matrix(I1) * A;
        torch::Tensor C, I2, g2;
        if (this->m_second)
        {
            C = p_F.transpose(-1, -2).matmul(p_F);
            I2 = .5 * (I1.square() - q.square() * C.square().sum({-1, -2}));
            g2 = 2. * matrix(q.square()) * (matrix(trace) * p_F - p_F.matmul(C)) - (4. / 3.) * matrix(I2) * A;
        }
        const auto w = this->_derivatives(I1, I2);
        const auto kappa = this->_field(this->m_kappa, J);
        const auto v = kappa * (this->m_volume == Volume::abaqus_arruda ? .5 * (J.square() - 1.)
                              : this->m_volume == Volume::logarithmic ? J.log() : J * (J - 1.));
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
        const auto dv = this->m_volume == Volume::abaqus_arruda ? kappa * J.square()
                      : this->m_volume == Volume::logarithmic ? kappa : kappa * J * (2. * J - 1.);
        auto tangent = matrix(matrix(dv)) * matrix_outer(A, A) - matrix(matrix(v)) * crossed;
        const auto add_invariant = [&](const double p_b, const torch::Tensor &p_w, const torch::Tensor &p_I,
                                       const torch::Tensor &p_g, const torch::Tensor &p_scaled_hessian)
        {
            const auto hessian = p_scaled_hessian - p_b * (matrix_outer(A, p_g) + matrix_outer(p_g, A)) +
                                 matrix(matrix(p_b * p_I)) * (crossed - p_b * matrix_outer(A, A));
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
            const auto H2 = 2. * (2. * matrix_outer(p_F, p_F) + matrix(matrix(trace)) * identity -
                                  torch::einsum("ik,eqlj->eqijkl", {eye, C}) -
                                  torch::einsum("eqil,eqkj->eqijkl", {p_F, p_F}) -
                                  torch::einsum("eqik,jl->eqijkl", {B, eye}));
            add_invariant(4. / 3., w.m_w2, I2, g2, matrix(matrix(q.square())) * H2);
        }
        return {stress, tangent};
    }
}  // namespace torchfea
