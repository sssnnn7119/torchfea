#include "model/loads/surface_pressure.h"
#include "model/elements/reference_cell.h"
#include <torch/library.h>
#include <algorithm>

namespace torchfea
{
    namespace
    {
        using Triple = std::tuple<Tensor, Tensor, Tensor>;
        using OptionalTensor = std::optional<Tensor>;

        /// Differentiates the ordered interpolation polynomial coefficients along one local axis.
        ///
        /// @param[in] p_coefficients Coefficients of the reference shape polynomial.
        /// @param[in] p_dimension Number of reference-coordinate components.
        /// @param[in] p_axis Coordinate axis used for this rotation.
        /// @return Ordered interpolation polynomial coefficients along one local axis.
        Tensor differentiate(const Tensor &p_coefficients, int64_t p_dimension, int64_t p_axis)
        {
            const auto powers = polynomial_powers(p_dimension);
            TORCH_CHECK_VALUE(p_axis >= 0 && p_axis < p_dimension &&
                                  p_coefficients.size(-1) <= static_cast<int64_t>(powers.size()),
                              "Invalid polynomial derivative");
            auto result = at::zeros_like(p_coefficients);
            for (int term = 0; term < p_coefficients.size(-1); ++term)
            {
                auto derivative = powers[term];
                const int factor = derivative[p_axis]--;
                if (factor == 0)
                    continue;
                const auto target = std::find(powers.begin(), powers.end(), derivative) - powers.begin();
                result.select(-1, target).copy_(factor * p_coefficients.select(-1, term));
            }
            return result;
        }

        /// Evaluates monomials in the original element family's interpolation order.
        ///
        /// @param[in] p_local Coordinates in the reference cell.
        /// @param[in] p_terms Terms.
        /// @return Monomials in the original element family's interpolation order.
        Tensor basis(const Tensor &p_local, int64_t p_terms)
        {
            const int dimension = p_local.size(-1);
            const auto powers = polynomial_powers(dimension);
            TORCH_CHECK_VALUE((dimension == 2 || dimension == 3) && p_terms > 0 &&
                                  p_terms <= static_cast<int64_t>(powers.size()),
                              "Invalid interpolation coordinate shape");
            std::vector<Tensor> monomials;
            for (int term = 0; term < p_terms; ++term)
            {
                auto value = at::ones_like(p_local.select(-1, 0));
                for (int axis = 0; axis < dimension; ++axis)
                    if (powers[term][axis])
                        value = value * p_local.select(-1, axis).pow(powers[term][axis]);
                monomials.push_back(value);
            }
            return at::stack(monomials, -1);
        }

        /// Returns the reference polynomial, quadrature locations, weights and boundary topology.
        ///
        /// @param[in] p_like Reference tensor supplying dtype and device.
        /// @param[in] p_type Type.
        /// @return Reference polynomial, quadrature locations, weights and boundary topology.
        std::tuple<Tensor, Tensor, Tensor, std::vector<Tensor>> cell_data(const Tensor &p_like,
                                                                          const std::string &p_type)
        {
            const auto &cell = reference_cell(p_type);
            std::vector<Tensor> rows, faces;
            for (const auto &row : cell.m_coefficients)
                rows.push_back(at::tensor(row, at::kDouble));
            for (const auto &face : cell.m_faces)
                faces.push_back(at::tensor(face, at::kLong));
            return {at::stack(rows).to(p_like.options()),
                    points(cell.m_points).slice(1, 0, cell.m_dimension).to(p_like.options()),
                    at::tensor(cell.m_weights, at::kDouble).to(p_like.options()), faces};
        }

        /// Builds coefficient tensors through polynomial degree two.
        ///
        /// @param[in] p_value Value.
        /// @param[in] p_dimension Number of reference-coordinate components.
        /// @return Coefficient tensors through polynomial degree two.
        std::vector<Tensor> coefficients(const Tensor &p_value, int64_t p_dimension)
        {
            std::vector<Tensor> first, second;
            for (int axis = 0; axis < p_dimension; ++axis)
            {
                first.push_back(differentiate(p_value, p_dimension, axis));
                std::vector<Tensor> row;
                for (int other = 0; other < p_dimension; ++other)
                    row.push_back(differentiate(first.back(), p_dimension, other));
                second.push_back(at::stack(row));
            }
            return {p_value, at::stack(first), at::stack(second)};
        }

        /// Evaluates shape functions and the first two natural derivatives.
        ///
        /// @param[in] p_local Coordinates in the reference cell.
        /// @param[in] p_shapes Shapes.
        /// @return Shape functions and the first two natural derivatives.
        Triple interpolate(const Tensor &p_local, at::TensorList p_shapes)
        {
            const auto terms = basis(p_local, p_shapes[0].size(-1));
            return {at::einsum("am,...m->...a", {p_shapes[0], terms}),
                    at::einsum("iam,...m->...ia", {p_shapes[1], terms}),
                    at::einsum("ijam,...m->...ija", {p_shapes[2], terms})};
        }

        /// Pushes the quadrature weights, gradients and Hessians into physical space.
        ///
        /// @param[in] p_nodes Nodal coordinates in mesh order.
        /// @param[in] p_cells Cell connectivity in mesh order.
        /// @param[in] p_local Coordinates in the reference cell.
        /// @param[in] p_shapes Shapes.
        /// @param[in] p_weights Weights.
        /// @return Solid geometry.
        std::vector<Tensor> solid_geometry(const Tensor &p_nodes, const Tensor &p_cells,
                                           const Tensor &p_local, at::TensorList p_shapes,
                                           const Tensor &p_weights)
        {
            const auto [values, first, second] = interpolate(p_local, p_shapes);
            const auto vertices = p_nodes.index({p_cells});
            const auto jacobian = at::einsum("gma,eai->geim", {first, vertices});
            const auto inverse = jacobian.inverse();
            const auto gradients = at::einsum("gemi,gma->geia", {inverse, first});
            const auto weights = jacobian.det() * p_weights.unsqueeze(-1);
            const auto curvature = at::einsum("gmna,eai->geimn", {second, vertices});
            const auto inverse_curvature =
                -at::einsum("gemj,gepk,genl,gejnp->gemlk", {inverse, inverse, inverse, curvature});
            const auto hessian = at::einsum("gemi,genj,gmna->geija", {inverse, inverse, second}) +
                                 at::einsum("gemij,gma->geija", {inverse_curvature, first});
            return {values.unsqueeze(1), gradients, hessian, weights,
                    gradients * weights.unsqueeze(-1).unsqueeze(-1)};
        }

        /// Collects the lexicographically ordered COO entries and the element-to-COO scatter map.
        ///
        /// @param[in] p_cells Cell connectivity in mesh order.
        /// @return Lexicographically ordered COO entries and the element-to-COO scatter map.
        Triple indices(const Tensor &p_cells)
        {
            const auto width = p_cells.size(1), count = p_cells.size(0);
            auto dofs =
                3 * p_cells.transpose(0, 1).unsqueeze(1) + at::arange(3, p_cells.options()).view({1, 3, 1});
            const auto stride = dofs.max().item<int64_t>() + 1;
            auto keys = dofs.reshape({width * 3, 1, count}) * stride + dofs.reshape({1, width * 3, count});
            auto [unique, scatter, counts] = at::_unique2(keys.flatten(), true, true, false);
            return {dofs.flatten(),
                    at::stack({at::floor_divide(unique, stride), at::remainder(unique, stride)}), scatter};
        }

        /// Contracts nodal displacement with material-coordinate gradients to form F.
        ///
        /// @param[in] p_displacement Displacement.
        /// @param[in] p_cells Cell connectivity in mesh order.
        /// @param[in] p_gradients Derivatives at the integration points.
        /// @return Nodal displacement with material-coordinate gradients to form F.
        Tensor deformation(const Tensor &p_displacement, const Tensor &p_cells, const Tensor &p_gradients)
        {
            return at::eye(3, p_displacement.options()) +
                   at::einsum("eaj,geia->geji", {p_displacement.index({p_cells}), p_gradients});
        }

        /// Integrates the stress and, when requested, its closed-form tangent over a block.
        ///
        /// @param[in] p_stress First Piola stress in the element kernel convention.
        /// @param[in] p_elasticity Analytic material derivative of the stress.
        /// @param[in] p_gradients Derivatives at the integration points.
        /// @param[in] p_weighted Weighted.
        /// @param[in] p_force_only Whether to omit the tangent.
        /// @return Response.
        std::vector<Tensor> response(const Tensor &p_stress, const Tensor &p_elasticity,
                                     const Tensor &p_gradients, const Tensor &p_weighted, bool p_force_only)
        {
            auto force = at::einsum("geij,geia->aje", {p_stress, p_weighted});
            if (p_force_only)
                return {force};
            return {force, at::einsum("geijkl,gelb,geia->ajbke", {p_elasticity, p_gradients, p_weighted})};
        }

        /// Assembles the consistent vector mass matrix using the stiffness COO pattern.
        ///
        /// @param[in] p_values Values corresponding to the entries in index order.
        /// @param[in] p_weights Weights.
        /// @param[in] p_density Mass per unit reference volume.
        /// @param[in] p_scatter Scatter.
        /// @param[in] p_size Receives the number of entries required.
        /// @param[in] p_rotation Rotation.
        /// @return Consistent vector mass matrix using the stiffness COO pattern.
        Tensor mass(const Tensor &p_values, const Tensor &p_weights, const Tensor &p_density,
                    const Tensor &p_scatter, int64_t p_size, const OptionalTensor &p_rotation)
        {
            const auto entries = at::einsum("gea,geb,ge->abe", {p_values, p_values, p_weights * p_density});
            const auto eye = at::eye(3, entries.options());
            const auto metric = p_rotation ? p_rotation->matmul(p_rotation->transpose(0, 1)) : eye;
            const auto full = at::einsum("abe,jk->ajbke", {entries, metric});
            return at::zeros({p_size}, entries.options()).scatter_add(0, p_scatter, full.flatten());
        }

        /// Computes oriented, area-weighted normals at each face quadrature point.
        ///
        /// @param[in] p_nodes Nodal coordinates in mesh order.
        /// @param[in] p_cells Cell connectivity in mesh order.
        /// @param[in] p_gradient Gradient.
        /// @return Oriented, area-weighted normals at each face quadrature point.
        Tensor normal(const Tensor &p_nodes, const Tensor &p_cells, const Tensor &p_gradient)
        {
            const auto tangents = at::einsum("gma,eai->gemi", {p_gradient, p_nodes.index({p_cells})});
            return at::cross(tangents.select(2, 0), tangents.select(2, 1), -1);
        }

        TORCH_LIBRARY_FRAGMENT(torchfea, m)
        {
#define TORCHFEA_ELEMENT_OP(name, fn)                                                                        \
    m.def(name, torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(fn)))
            TORCHFEA_ELEMENT_OP("cell_data", cell_data);
            TORCHFEA_ELEMENT_OP("cell_derivative", differentiate);
            TORCHFEA_ELEMENT_OP("cell_coefficients", coefficients);
            TORCHFEA_ELEMENT_OP("cell_basis", basis);
            TORCHFEA_ELEMENT_OP("cell_interpolate", interpolate);
            TORCHFEA_ELEMENT_OP("solid_geometry", solid_geometry);
            TORCHFEA_ELEMENT_OP("cell_indices", indices);
            TORCHFEA_ELEMENT_OP("deformation_gradient", deformation);
            TORCHFEA_ELEMENT_OP("solid_response", response);
            TORCHFEA_ELEMENT_OP("solid_mass", mass);
            TORCHFEA_ELEMENT_OP("surface_normal", normal);
            TORCHFEA_ELEMENT_OP("surface_pressure", surface_pressure);
#undef TORCHFEA_ELEMENT_OP
        }
    } // namespace
} // namespace torchfea
