#include "model/elements/dimension3/C3base.h"
#include "bindings/definition_fields.h"

namespace torchfea
{
    Element_3D::Element_3D(const ReferenceCell &p_cell) : m_cell(p_cell) {}

    void Element_3D::initialize(const ElementBlock &p_block, const Tensor &p_nodes,
                                const std::optional<MaterialRegion> &p_region, bool p_with_tangent)
    {
        const auto width = static_cast<int64_t>(this->m_cell.m_coefficients.size());
        auto connectivity = at::tensor(p_block.m_indices, at::kLong).view({-1, width}).to(p_nodes.device());
        ReferenceGeometry reference{.m_nodes = p_nodes};
        const auto vertices = p_nodes.index({connectivity});
        const auto natural = this->m_cell.shape_functions().second.to(p_nodes.device());
        const auto jacobian = at::einsum("gma,eai->geim", {natural, vertices});
        const auto inverse = jacobian.inverse();
        reference.m_shape_gradient = at::einsum("gemi,gma->geia", {inverse, natural});
        reference.m_volume = jacobian.det() *
                             at::tensor(this->m_cell.m_weights, p_nodes.options()).unsqueeze(-1);
        this->initialize_block(p_block, p_nodes, std::move(connectivity), p_region, p_with_tangent);
        this->m_reference = std::move(reference);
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
        const auto indices = Element_3D::definition_indices(cells);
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

    Tensor Element_3D::get_deformation_gradient(const Tensor &p_U) const
    {
        auto Ugrad = p_U.new_zeros({this->m_reference.m_shape_gradient.size(0), p_U.size(0), 3, 3});
        for (int64_t i = 0; i < p_U.size(1); ++i)
            Ugrad = Ugrad + at::einsum("gei,ej->geji", {this->m_reference.m_shape_gradient.select(3, i), p_U.select(1, i)});
        auto F = Ugrad.clone();
        F.select(2, 0).select(2, 0).add_(1);
        F.select(2, 1).select(2, 1).add_(1);
        F.select(2, 2).select(2, 2).add_(1);
        return F;
    }

    Element_3D::CellEvaluation Element_3D::evaluate(const Tensor &p_U, int64_t p_first_cell,
                                                   bool p_derivatives, bool p_tangent) const
    {
        TORCH_CHECK_VALUE(p_first_cell == 0 && p_U.size(0) == this->cells().size(0), "Expected the whole element block");
        const auto F = this->get_deformation_gradient(p_U);
        const auto material = this->m_material->evaluate(F, 0, this->cells().size(0), p_derivatives, p_tangent);
        const auto &gaussian_weight = this->m_reference.m_volume;
        const auto &shape_function_d1_gaussian = this->m_reference.m_shape_gradient;
        CellEvaluation result;
        result.m_energy = at::einsum("ge,ge->", {material.m_energy_density.view_as(gaussian_weight), gaussian_weight});
        if (p_derivatives)
        {
            const auto dNW = shape_function_d1_gaussian * gaussian_weight.unsqueeze(-1).unsqueeze(-1);
            const auto s = material.m_stress.view({-1, p_U.size(0), 3, 3});
            result.m_residual = at::einsum("geij,geia->aje", {s, dNW});
            if (p_tangent)
            {
                const auto C = material.m_elasticity.view({-1, p_U.size(0), 3, 3, 3, 3}).transpose(-2, -1);
                result.m_tangent = at::einsum("geijkl,gelb,geia->ajbke", {C, shape_function_d1_gaussian, dNW});
            }
        }
        return result;
    }
} // namespace torchfea
