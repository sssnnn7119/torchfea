#include "model/elements/dimension3/tetrahedral.h"
#include "model/elements/materials/hyperelastic.h"
namespace torchfea
{
    namespace
    {
        /// Forms the three directed tetrahedron edges.
        /// @param[in] p_positions Batched deformed cell vertices in model coordinates.
        /// @return Batched edge matrices with edges stored in rows.
        Tensor edges(const Tensor &p_positions)
        {
            return p_positions.slice(1, 1, 4) - p_positions.slice(1, 0, 1);
        }
    } // namespace
    C3D4::C3D4(const ElementBlock &p_block, const Tensor &p_reference)
    {
        m_nodes = connectivity(p_block.m_tetrahedra);
        const auto reference_edges = edges(p_reference.index({m_nodes}));
        const auto determinants = at::linalg_det(reference_edges);
        TORCH_CHECK((determinants > 0).all().item<bool>(), "C3D4 needs positively oriented tetrahedra");
        m_inverse = at::linalg_inv(reference_edges);
        m_shape_gradient = at::cat({-m_inverse.sum(2, true), m_inverse}, 2);
        m_volume = determinants / 6;
        m_mu = at::tensor(p_block.m_mu, at::kDouble);
        m_kappa = at::tensor(p_block.m_kappa, at::kDouble);
    }
    CellResponse C3D4::evaluate(const Tensor &p_positions, int64_t p_first_cell, bool p_derivatives, bool p_tangent) const
    {
        const auto count = p_positions.size(0);
        const auto gradient = m_inverse.narrow(0, p_first_cell, count).bmm(edges(p_positions));
        const auto material = neo_hookean_response(gradient, m_mu.narrow(0, p_first_cell, count),
                                                  m_kappa.narrow(0, p_first_cell, count), p_derivatives, p_tangent);
        const auto volume = m_volume.narrow(0, p_first_cell, count);
        CellResponse response;
        response.m_energy = volume * material.m_energy_density;
        if (p_derivatives)
        {
            const auto shape = m_shape_gradient.narrow(0, p_first_cell, count);
            const auto weighted_shape = shape * volume.view({-1, 1, 1});
            response.m_residual = weighted_shape.transpose(1, 2).bmm(material.m_stress).flatten(1);
            if (!p_tangent)
            {
                return response;
            }
            // K_aj,bl = V N_a,i C_ij,kl N_b,k for the constant-gradient tetrahedron.
            const auto columns = at::einsum("eijkl,ekb->eijbl", {material.m_elasticity, shape});
            response.m_tangent = at::einsum("eia,eijbl->eajbl", {weighted_shape, columns})
                                     .reshape({count, 12, 12});
        }
        return response;
    }
} // namespace torchfea
