#include "model/elements/dimension3/C3base.h"
#include "bindings/definition_fields.h"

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

    Element_3D::Element_3D(const ReferenceCell &p_cell) : m_cell(p_cell) {}

    void Element_3D::initialize(const ElementBlock &p_block, const Tensor &p_nodes,
                                const std::optional<MaterialRegion> &p_region, bool p_with_tangent)
    {
        const auto width = static_cast<int64_t>(m_cell.m_coefficients.size());
        auto connectivity = at::tensor(p_block.m_indices, at::kLong).view({-1, width}).to(p_nodes.device());
        ReferenceGeometry reference{.m_nodes = p_nodes};
        const auto vertices = reference.m_nodes.index({connectivity});
        if (m_cell.m_mapping == ReferenceCell::Mapping::affine_tetrahedron && !p_region)
        {
            const auto reference_edges = tetrahedron_edges(vertices);
            const auto determinants = at::linalg_det(reference_edges);
            TORCH_CHECK((determinants > 0).all().item<bool>(), "C3D4 needs positively oriented tetrahedra");
            reference.m_inverse = at::linalg_inv(reference_edges);
            reference.m_shape_gradient = at::cat({-reference.m_inverse.sum(2, true), reference.m_inverse}, 2);
            reference.m_volume = determinants / (1.0 / m_cell.m_weights.front());
        }
        else
        {
            const auto natural = m_cell.shape_functions().second.to(p_nodes.device()).unsqueeze(1);
            const auto mapping = natural.matmul(vertices);
            reference.m_shape_gradient = at::linalg_solve(mapping, natural);
            reference.m_volume = at::linalg_det(mapping) *
                                 at::tensor(m_cell.m_weights, at::kDouble).to(p_nodes.device()).unsqueeze(1);
        }
        initialize_block(p_block, p_nodes, std::move(connectivity), p_region, p_with_tangent);
        m_reference = std::move(reference);
    }


    void Element_3D::prepare_definition(DefinitionFields &p_element, const Tensor &p_nodes)
    {
        const auto cells = p_element.get_field(&ElementMembers::m_connectivity).value();
        const auto [coefficients, quadrature, reference_weights, face_rows] =
            reference_cell_data(p_nodes, p_element.m_type);
        const auto [shape_values, natural_gradients, natural_hessians] =
            interpolate_shapes(quadrature, shape_coefficients(coefficients, 3));
        const auto vertices = p_nodes.index({cells});
        const auto jacobian = at::einsum("gma,eai->geim", {natural_gradients, vertices});
        const auto inverse = jacobian.inverse();
        const auto gradients = at::einsum("gemi,gma->geia", {inverse, natural_gradients});
        const auto weights = jacobian.det() * reference_weights.unsqueeze(-1);
        const auto curvature = at::einsum("gmna,eai->geimn", {natural_hessians, vertices});
        const auto inverse_curvature =
            -at::einsum("gemj,gepk,genl,gejnp->gemlk", {inverse, inverse, inverse, curvature});
        const auto hessians = at::einsum("gemi,genj,gmna->geija", {inverse, inverse, natural_hessians}) +
                              at::einsum("gemij,gma->geija", {inverse_curvature, natural_gradients});
        const auto indices = definition_indices(cells);
        p_element.write(&ElementMembers::m_shape_function_d0_gaussian, shape_values.unsqueeze(1));
        p_element.write(&ElementMembers::m_shape_function_d1_gaussian, gradients);
        p_element.write(&ElementMembers::m_shape_function_d2_gaussian, hessians);
        p_element.write(&ElementMembers::m_gaussian_weight, weights);
        p_element.write(&ElementMembers::m_d_nw, gradients * weights.unsqueeze(-1).unsqueeze(-1));
        p_element.write(&AssemblyIndicesMembers::m_indices_force, indices.m_force_indices);
        p_element.write(&AssemblyIndicesMembers::m_indices_matrix, indices.m_matrix_indices);
        p_element.write(&AssemblyIndicesMembers::m_index_matrix_coalesce, indices.m_coalesce_indices);
    }

    Element_3D::DefinitionIndices Element_3D::definition_indices(const Tensor &p_cells)
    {
        const auto nodes_per_cell = p_cells.size(1);
        const auto cell_count = p_cells.size(0);
        const auto dofs =
            3 * p_cells.transpose(0, 1).unsqueeze(1) + at::arange(3, p_cells.options()).view({1, 3, 1});
        const auto stride = dofs.max().item<int64_t>() + 1;
        const auto keys =
            dofs.reshape({nodes_per_cell * 3, 1, cell_count}) * stride +
            dofs.reshape({1, nodes_per_cell * 3, cell_count});
        const auto [unique, coalesce, entry_counts] = at::_unique2(keys.flatten(), true, true, false);
        return {dofs.flatten(),
                at::stack({at::floor_divide(unique, stride), at::remainder(unique, stride)}), coalesce};
    }

    Element_3D::CellEvaluation Element_3D::evaluate(const Tensor &p_positions, int64_t p_first_cell,
                                                    bool p_derivatives, bool p_tangent) const
    {
        if (m_reference.m_inverse.defined())
            return evaluate_constant_gradient(p_positions, p_first_cell, p_derivatives, p_tangent);

        const auto count = p_positions.size(0), width = p_positions.size(1);
        const auto shape = m_reference.m_shape_gradient.narrow(1, p_first_cell, count);
        const auto volume = m_reference.m_volume.narrow(1, p_first_cell, count);
        const auto gradient = shape.matmul(p_positions).transpose(-1, -2);
        const auto material =
            m_material->evaluate(gradient, p_first_cell, cells().size(0), p_derivatives, p_tangent);
        CellEvaluation result;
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

    Element_3D::CellEvaluation Element_3D::evaluate_constant_gradient(const Tensor &p_positions, int64_t p_first_cell,
                                                                bool p_derivatives, bool p_tangent) const
    {
        const auto count = p_positions.size(0);
        const auto gradient =
            m_reference.m_inverse.narrow(0, p_first_cell, count).bmm(tetrahedron_edges(p_positions));
        const auto material = m_material->evaluate(gradient.unsqueeze(0).transpose(-1, -2), p_first_cell,
                                                   cells().size(0), p_derivatives, p_tangent);
        const auto volume = m_reference.m_volume.narrow(0, p_first_cell, count);
        CellEvaluation response;
        response.m_energy = volume * material.m_energy_density;
        if (p_derivatives)
        {
            const auto shape = m_reference.m_shape_gradient.narrow(0, p_first_cell, count);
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
