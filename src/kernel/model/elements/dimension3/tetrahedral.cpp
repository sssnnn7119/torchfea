#include "model/elements/dimension3/tetrahedral.h"
#include "model/elements/materials/hyperelastic.h"
#include "model/elements/materials/linear.h"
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
        m_nodes = at::tensor(p_block.m_indices, at::kLong).view({-1, 4});
        const auto reference_edges = edges(p_reference.index({m_nodes}));
        const auto determinants = at::linalg_det(reference_edges);
        TORCH_CHECK((determinants > 0).all().item<bool>(), "C3D4 needs positively oriented tetrahedra");
        m_inverse = at::linalg_inv(reference_edges);
        m_shape_gradient = at::cat({-m_inverse.sum(2, true), m_inverse}, 2);
        m_volume = determinants / 6;
        m_material = p_block.m_material;
        m_first_parameter = at::tensor(p_block.m_first_parameter, at::kDouble).to(p_reference.device());
        m_second_parameter = at::tensor(p_block.m_second_parameter, at::kDouble).to(p_reference.device());
    }
    CellResponse C3D4::evaluate(const Tensor &p_positions, int64_t p_first_cell, bool p_derivatives,
                                bool p_tangent) const
    {
        const auto count = p_positions.size(0);
        const auto gradient = m_inverse.narrow(0, p_first_cell, count).bmm(edges(p_positions));
        const auto first = m_first_parameter.narrow(0, p_first_cell, count);
        const auto second = m_second_parameter.narrow(0, p_first_cell, count);
        const auto material = m_material == ElementBlock::Material::linear_elastic
                                  ? linear_elastic_response(gradient, first, second, p_derivatives, p_tangent)
                                  : neo_hookean_response(gradient, first, second, p_derivatives, p_tangent);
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
            response.m_tangent =
                at::einsum("eia,eijbl->eajbl", {weighted_shape, columns}).reshape({count, 12, 12});
        }
        return response;
    }
} // namespace torchfea
