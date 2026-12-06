#include "model/elements/dimension3/base.h"

namespace torchfea
{
    namespace
    {
        /// Forms the three directed edges from the first tetrahedron vertex.
        /// @param[in] p_positions Cartesian vertex positions [cell, node, axis].
        /// @return Batched matrices with the edge vectors in rows.
        Tensor tetrahedron_edges(const Tensor &p_positions)
        {
            return p_positions.slice(1, 1, 4) - p_positions.slice(1, 0, 1);
        }
    } // namespace

    Element3D::Element3D(const ReferenceCell &p_cell, const ElementBlock &p_block, const Tensor &p_reference,
                         const std::optional<MaterialRegion> &p_region)
        : BaseElement(p_cell, p_block, p_region, p_reference.device())
    {
        const auto reference_nodes = p_reference.index({m_nodes});
        if (p_cell.m_mapping == ReferenceCell::Mapping::affine_tetrahedron && !p_region)
        {
            const auto reference_edges = tetrahedron_edges(reference_nodes);
            const auto determinants = at::linalg_det(reference_edges);
            TORCH_CHECK((determinants > 0).all().item<bool>(), "C3D4 needs positively oriented tetrahedra");
            m_reference_inverse = at::linalg_inv(reference_edges);
            m_shape_gradient = at::cat({-m_reference_inverse.sum(2, true), m_reference_inverse}, 2);
            m_volume = determinants / (1.0 / p_cell.m_weights.front());
            return;
        }
        const auto natural = p_cell.shape_functions().second.to(p_reference.device()).unsqueeze(1);
        const auto mapping = natural.matmul(reference_nodes);
        m_shape_gradient = at::linalg_solve(mapping, natural);
        m_volume = at::linalg_det(mapping) *
                   at::tensor(p_cell.m_weights, at::kDouble).to(p_reference.device()).unsqueeze(1);
    }

    Element3D::QuadratureGeometry
    Element3D::quadrature_geometry(const Tensor &p_nodes, const Tensor &p_cells, const Tensor &p_values,
                                   const Tensor &p_first, const Tensor &p_second, const Tensor &p_weights)
    {
        const auto vertices = p_nodes.index({p_cells});
        const auto jacobian = at::einsum("gma,eai->geim", {p_first, vertices});
        const auto inverse = jacobian.inverse();
        const auto gradients = at::einsum("gemi,gma->geia", {inverse, p_first});
        const auto weights = jacobian.det() * p_weights.unsqueeze(-1);
        const auto curvature = at::einsum("gmna,eai->geimn", {p_second, vertices});
        const auto inverse_curvature =
            -at::einsum("gemj,gepk,genl,gejnp->gemlk", {inverse, inverse, inverse, curvature});
        const auto hessian = at::einsum("gemi,genj,gmna->geija", {inverse, inverse, p_second}) +
                             at::einsum("gemij,gma->geija", {inverse_curvature, p_first});
        return {p_values.unsqueeze(1), gradients, hessian, weights,
                gradients * weights.unsqueeze(-1).unsqueeze(-1)};
    }

    Tensor Element3D::deformation_gradient(const Tensor &p_displacement, const Tensor &p_cells,
                                           const Tensor &p_gradients)
    {
        return at::eye(3, p_displacement.options()) +
               at::einsum("eaj,geia->geji", {p_displacement.index({p_cells}), p_gradients});
    }

    std::vector<Tensor> Element3D::integrate_response(const Tensor &p_stress, const Tensor &p_elasticity,
                                                      const Tensor &p_gradients, const Tensor &p_weighted,
                                                      bool p_force_only)
    {
        auto force = at::einsum("geij,geia->aje", {p_stress, p_weighted});
        if (p_force_only)
            return {force};
        return {force, at::einsum("geijkl,gelb,geia->ajbke", {p_elasticity, p_gradients, p_weighted})};
    }

    Tensor Element3D::mass_matrix(const Tensor &p_values, const Tensor &p_weights, const Tensor &p_density,
                                  const Tensor &p_scatter, int64_t p_size,
                                  const std::optional<Tensor> &p_rotation)
    {
        const auto entries = at::einsum("gea,geb,ge->abe", {p_values, p_values, p_weights * p_density});
        const auto eye = at::eye(3, entries.options());
        const auto metric = p_rotation ? p_rotation->matmul(p_rotation->transpose(0, 1)) : eye;
        const auto full = at::einsum("abe,jk->ajbke", {entries, metric});
        return at::zeros({p_size}, entries.options()).scatter_add(0, p_scatter, full.flatten());
    }

    Tensor Element3D::volume(const Tensor &p_weights, const std::optional<Tensor> &p_gradient)
    {
        return p_gradient ? (p_weights * p_gradient->det()).sum() : p_weights.sum();
    }

    CellResponse Element3D::evaluate(const Tensor &p_positions, int64_t p_first_cell, bool p_derivatives,
                                     bool p_tangent) const
    {
        if (m_reference_inverse.defined())
            return evaluate_constant_gradient(p_positions, p_first_cell, p_derivatives, p_tangent);

        const auto count = p_positions.size(0), width = p_positions.size(1);
        const auto shape = m_shape_gradient.narrow(1, p_first_cell, count);
        const auto volume = m_volume.narrow(1, p_first_cell, count);
        const auto gradient = shape.matmul(p_positions).transpose(-1, -2);
        const auto material =
            m_material->evaluate(gradient, p_first_cell, m_nodes.size(0), p_derivatives, p_tangent);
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

    CellResponse Element3D::evaluate_constant_gradient(const Tensor &p_positions, int64_t p_first_cell,
                                                       bool p_derivatives, bool p_tangent) const
    {
        const auto count = p_positions.size(0);
        const auto gradient =
            m_reference_inverse.narrow(0, p_first_cell, count).bmm(tetrahedron_edges(p_positions));
        const auto material = m_material->evaluate(gradient.unsqueeze(0).transpose(-1, -2), p_first_cell,
                                                   m_nodes.size(0), p_derivatives, p_tangent);
        const auto volume = m_volume.narrow(0, p_first_cell, count);
        CellResponse response;
        response.m_energy = volume * material.m_energy_density;
        if (p_derivatives)
        {
            const auto shape = m_shape_gradient.narrow(0, p_first_cell, count);
            const auto weighted_shape = shape * volume.view({-1, 1, 1});
            response.m_residual = weighted_shape.transpose(1, 2).bmm(material.m_stress).flatten(1);
            if (p_tangent)
            {
                const auto columns = at::einsum("eijkl,ekb->eijbl", {material.m_elasticity, shape});
                const auto dofs = 3 * p_positions.size(1);
                response.m_tangent =
                    at::einsum("eia,eijbl->eajbl", {weighted_shape, columns}).reshape({count, dofs, dofs});
            }
        }
        return response;
    }
} // namespace torchfea
