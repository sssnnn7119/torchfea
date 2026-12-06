#include "model/loads/isoparametric_pressure.h"
#include "model/elements/dimension3/surfaces/base_surface.h"

namespace torchfea
{
    IsoparametricPressure::IsoparametricPressure(int p_width, const std::vector<int32_t> &p_indices,
                                                 at::Device p_device)
    {
        m_nodes = at::tensor(p_indices, at::kLong).view({-1, p_width});
        const auto &surface = reference_surface(surface_name(p_width));
        const auto [n, dn] = surface.shape_functions();
        m_mapping = at::cat({n.unsqueeze(1), dn}, 1).to(p_device);
        m_weights = at::tensor(surface.reference().m_weights, at::kDouble).to(p_device) / 3;
    }

    CellResponse IsoparametricPressure::evaluate(const Tensor &p_positions, int64_t, bool p_derivatives,
                                                 bool p_tangent) const
    {
        const auto mapped = m_mapping.unsqueeze(1).matmul(p_positions);
        const auto a = mapped.select(2, 0), b = mapped.select(2, 1), c = mapped.select(2, 2);
        const auto bc = at::cross(b, c, -1);
        CellResponse result;
        result.m_energy = at::einsum("gei,gei,g->e", {a, bc, m_weights});
        if (!p_derivatives)
            return result;
        const auto cofactor = at::stack({bc, at::cross(c, a, -1), at::cross(a, b, -1)}, 2);
        result.m_residual = at::einsum("gma,gemi,g->eai", {m_mapping, cofactor, m_weights}).flatten(1);
        if (p_tangent)
        {
            // d(cofactor)_mi / d(mapped)_nj = eps_mnk eps_ijl mapped_kl.
            const auto identity = at::eye(3, p_positions.options());
            const auto epsilon = at::cross(identity.unsqueeze(1).expand({3, 3, 3}),
                                           identity.unsqueeze(0).expand({3, 3, 3}), 2);
            const auto local = at::einsum("mnk,gekl,ijl->geminj", {epsilon, mapped, epsilon});
            const auto directions = at::einsum("geminj,gnb->gemibj", {local, m_mapping});
            result.m_tangent =
                at::einsum("g,gma,gemibj->eaibj", {m_weights, m_mapping, directions})
                    .reshape({p_positions.size(0), 3 * p_positions.size(1), 3 * p_positions.size(1)});
        }
        return result;
    }
} // namespace torchfea
