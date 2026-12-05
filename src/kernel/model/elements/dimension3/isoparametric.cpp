#include "model/elements/dimension3/isoparametric.h"
#include "model/elements/reference_cell.h"
#include "model/elements/materials/hyperelastic.h"
#include "model/elements/materials/linear.h"
#include "model/elements/materials/region_response.h"

namespace torchfea
{
    IsoparametricSolid::IsoparametricSolid(const ElementBlock &p_block, const Tensor &p_reference,
                                           std::optional<MaterialRegion> p_region)
        : m_material(p_block.m_material), m_region(std::move(p_region))
    {
        const auto &rule = reference_cell(p_block.m_type);
        m_nodes = at::tensor(p_block.m_indices, at::kLong)
                      .view({-1, static_cast<int64_t>(rule.m_coefficients.size())});
        const auto natural = rule.shape_functions().second.to(p_reference.device()).unsqueeze(1);
        const auto mapping = natural.matmul(p_reference.index({m_nodes}));
        m_shape_gradient = at::linalg_solve(mapping, natural);
        m_volume = at::linalg_det(mapping) * at::tensor(rule.m_weights, at::kDouble).to(p_reference.device()).unsqueeze(1);
        m_first_parameter = at::tensor(p_block.m_first_parameter, at::kDouble).to(p_reference.device());
        m_second_parameter = at::tensor(p_block.m_second_parameter, at::kDouble).to(p_reference.device());
    }

    CellResponse IsoparametricSolid::evaluate(const Tensor &p_positions, int64_t p_first_cell,
                                              bool p_derivatives, bool p_tangent) const
    {
        const auto count = p_positions.size(0), width = p_positions.size(1);
        const auto shape = m_shape_gradient.narrow(1, p_first_cell, count);
        const auto volume = m_volume.narrow(1, p_first_cell, count);
        const auto gradient = shape.matmul(p_positions).reshape({-1, 3, 3});
        MaterialResponse material;
        if (m_region)
            material = region_response(*m_region, gradient.view({-1, count, 3, 3}).transpose(-1, -2),
                                       p_first_cell, m_nodes.size(0), p_derivatives, p_tangent);
        else
        {
            const auto first =
                m_first_parameter.narrow(0, p_first_cell, count).expand_as(volume).reshape({-1});
            const auto second =
                m_second_parameter.narrow(0, p_first_cell, count).expand_as(volume).reshape({-1});
            material = m_material == ElementBlock::Material::linear_elastic
                           ? linear_elastic_response(gradient, first, second, p_derivatives, p_tangent)
                           : neo_hookean_response(gradient, first, second, p_derivatives, p_tangent);
        }
        CellResponse result;
        result.m_energy = (material.m_energy_density.view_as(volume) * volume).sum(0);
        if (p_derivatives)
        {
            const auto weighted = shape * volume.unsqueeze(-1).unsqueeze(-1);
            const auto stress = material.m_stress.view({-1, count, 3, 3});
            result.m_residual = at::einsum("geia,geij->eaj", {weighted, stress}).flatten(1);
            if (p_tangent)
            {
                const auto elasticity = material.m_elasticity.view({-1, count, 3, 3, 3, 3});
                const auto columns = at::einsum("geijkl,gekb->geijbl", {elasticity, shape});
                result.m_tangent = at::einsum("geia,geijbl->eajbl", {weighted, columns})
                                       .reshape({count, 3 * width, 3 * width});
            }
        }
        return result;
    }
} // namespace torchfea
