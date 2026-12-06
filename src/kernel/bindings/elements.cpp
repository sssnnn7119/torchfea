#include "model/mesh_operations.h"
#include "bindings/c_api.h"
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

        /// Maps reference shape values at quadrature points to physical coordinates.
        Tensor quadrature_positions(const Tensor &p_nodes, const Tensor &p_cells, const Tensor &p_shapes)
        {
            return at::einsum("ga,eai->gei", {p_shapes, p_nodes.index({p_cells})});
        }

        /// Returns physical solid quadrature coordinates using the element's interpolation polynomial.
        Tensor solid_positions(const Tensor &p_nodes, const Tensor &p_cells, const Tensor &p_local,
                               const Tensor &p_coefficients)
        {
            auto coefficients = p_coefficients.to(p_nodes);
            return quadrature_positions(
                p_nodes, p_cells, basis(p_local.to(p_nodes), coefficients.size(-1)).matmul(coefficients.t()));
        }

        /// Maps global displacements to the material frame before invoking the material callback.
        Tensor local_displacement(const Tensor &p_displacement, const OptionalTensor &p_rotation)
        {
            return p_rotation ? p_displacement.matmul(*p_rotation) : p_displacement;
        }

        /// Validates and deduplicates local element row numbers assigned to a material.
        Tensor material_rows(const Tensor &p_input, int64_t p_count, const std::string &p_name)
        {
            const auto rows = p_input.to(at::kCPU, at::kLong).flatten();
            TORCH_CHECK_VALUE(!rows.numel() || ((rows >= 0) & (rows < p_count)).all().item<bool>(),
                              "Material '", p_name, "' contains an out-of-range element index.");
            return std::get<0>(at::_unique2(rows, true, false, false));
        }

        /// Evaluates the surface area factor from the metric at each quadrature point.
        Tensor surface_jacobian(const Tensor &p_nodes, const Tensor &p_cells, const Tensor &p_gradients)
        {
            const auto tangents = at::einsum("gma,eai->geim", {p_gradients, p_nodes.index({p_cells})});
            return tangents.transpose(-1, -2).matmul(tangents).det().sqrt();
        }

        /// Returns the deformation invariants consumed by editable material callbacks.
        std::vector<Tensor> material_invariants(const Tensor &p_gradient)
        {
            const auto determinant = p_gradient.det();
            const auto scale = determinant.pow(-2.0 / 3.0);
            return {p_gradient, determinant, scale, p_gradient.inverse(),
                    p_gradient.square().sum({-1, -2}) * scale};
        }

        /// Combines material responses in element order. Empty index vectors denote full-block assignments.
        Tensor sum_regions(const Tensor &p_gradient, at::TensorList p_values, at::TensorList p_regions,
                           int64_t p_rank)
        {
            TORCH_CHECK_VALUE(p_values.size() == p_regions.size() &&
                                  (p_rank == 0 || p_rank == 2 || p_rank == 4),
                              "Invalid material contributions");
            std::vector<int64_t> sizes{p_gradient.size(0), p_gradient.size(1)};
            sizes.insert(sizes.end(), p_rank, 3);
            auto result = p_gradient.new_zeros(sizes);
            for (size_t i = 0; i < p_values.size(); ++i)
            {
                if (p_regions[i].numel() == 0)
                    result = result + p_values[i];
                else if (p_rank == 0)
                    result = result + at::zeros_like(result).index_copy(1, p_regions[i], p_values[i]);
                else
                    result = result.index_add(1, p_regions[i], p_values[i]);
            }
            return result;
        }

        /// Transforms element forces and analytical tangents to global axes and coalesces repeated entries.
        std::vector<Tensor> global_response(const Tensor &p_force, const OptionalTensor &p_tangent,
                                            const OptionalTensor &p_rotation, const Tensor &p_scatter,
                                            int64_t p_count)
        {
            const auto force = p_rotation ? at::einsum("mj,aje->ame", {*p_rotation, p_force}) : p_force;
            if (!p_tangent)
                return {force.flatten()};
            const auto tangent =
                p_rotation ? at::einsum("mj,ajbke,nk->ambne", {*p_rotation, *p_tangent, *p_rotation})
                           : *p_tangent;
            return {force.flatten(),
                    tangent.new_zeros({p_count}).scatter_add(0, p_scatter, tangent.flatten())};
        }

        /// Evaluates editable material laws on their assigned rows and assembles the block response.
        /// @param[in] p_names Material registry keys in assignment order.
        /// @param[in] p_selections Optional element rows for the material with the same index.
        /// @param[in] p_gradient Deformation gradient in quadrature and element order.
        /// @param[in] p_energy Requests energy density, otherwise first Piola stress and analytic tangent.
        /// @return Integrated material contributions in their original quadrature and element order.
        std::vector<Tensor> material_response(const std::vector<std::string> &p_names, const std::vector<OptionalTensor> &p_selections,
                                              const Tensor &p_gradient, bool p_energy)
        {
            TORCH_CHECK_VALUE(p_names.size() == p_selections.size(), "Each material requires a corresponding selection");
            const auto arguments = p_energy ? std::vector<Tensor>{p_gradient} : material_invariants(p_gradient);
            std::vector<Tensor> rows, primary, tangents;
            for (size_t region = 0; region < p_names.size(); ++region)
            {
                const auto &selection = p_selections[region];
                rows.push_back(selection ? selection->to(p_gradient.device()) : at::empty({0}, p_gradient.options().dtype(at::kLong)));
                std::vector<Tensor> inputs;
                for (const auto &field : arguments)
                    inputs.push_back(selection ? field.index_select(1, rows.back()) : field);
                const auto output = host_callback(TORCHFEA_EVALUATE_MATERIAL, c10::ivalue::Tuple::create({p_names[region], inputs}));
                if (p_energy)
                    primary.push_back(output.toTensor());
                else
                {
                    const auto &pair = output.toTupleRef().elements();
                    TORCH_CHECK_VALUE(pair.size() == 2, "Expected stress and analytic tangent from material");
                    primary.push_back(pair[0].toTensor());
                    tangents.push_back(pair[1].toTensor());
                }
            }
            if (p_energy)
                return {sum_regions(p_gradient, primary, rows, 0)};
            return {sum_regions(p_gradient, primary, rows, 2), sum_regions(p_gradient, tangents, rows, 4)};
        }

        /// Integrates a solid's local constitutive response and assembles the rotated COO entries.
        /// @return Force indices and values, followed by tangent indices and values when requested.
        std::vector<Tensor> solid_stiffness(const Tensor &p_field, const OptionalTensor &p_rotation, bool p_force_only,
                                            const Tensor &p_gradients, const Tensor &p_weighted,
                                            const Tensor &p_scatter, const Tensor &p_force_indices, const Tensor &p_matrix_indices)
        {
            const auto law = host_callback(TORCHFEA_EVALUATE_SOLID, local_displacement(p_field, p_rotation));
            const auto &pair = law.toTupleRef().elements();
            TORCH_CHECK_VALUE(pair.size() == 2, "Expected stress and analytic tangent from solid");
            const auto local = response(pair[0].toTensor(), pair[1].toTensor(), p_gradients, p_weighted, p_force_only);
            const auto global = global_response(local[0], p_force_only ? OptionalTensor{} : OptionalTensor{local[1]},
                                                p_rotation, p_scatter, p_matrix_indices.size(1));
            if (p_force_only)
                return {p_force_indices, global[0]};
            return {p_force_indices, global[0], p_matrix_indices, global[1]};
        }

        /// Integrates a scalar field or the current volume against the reference quadrature weights.
        Tensor integrate_field(const Tensor &p_weights, const OptionalTensor &p_field)
        {
            return p_field ? (p_weights * *p_field).sum() : p_weights.sum();
        }

        /// Integrates reference volume or deformed volume from the supplied deformation gradient.
        Tensor solid_volume(const Tensor &p_weights, const OptionalTensor &p_gradient)
        {
            return p_gradient ? integrate_field(p_weights, p_gradient->det()) : p_weights.sum();
        }

        /// Collects indexed element responses into the sparse COO fields of a part or assembly.
        /// @param[in] p_blocks Alternating index and value tensors from each block. Empty blocks are
        /// disabled.
        /// @param[in] p_dof_counts Instance sizes to advance the global index, empty for part-local assembly.
        /// @return Concatenated fields in input order with instance offsets applied to index tensors.
        std::vector<Tensor> collect_entries(const std::vector<std::vector<Tensor>> &p_blocks,
                                            at::IntArrayRef p_dof_counts)
        {
            TORCH_CHECK_VALUE(p_dof_counts.empty() || p_dof_counts.size() == p_blocks.size(),
                              "Each placed instance needs a coordinate count");
            std::vector<std::vector<Tensor>> fields;
            int64_t offset = 0;
            for (size_t i = 0; i < p_blocks.size(); ++i)
            {
                const auto &block = p_blocks[i];
                if (!block.empty())
                {
                    if (fields.empty())
                        fields.resize(block.size());
                    TORCH_CHECK_VALUE(block.size() == fields.size() && block.size() % 2 == 0,
                                      "Invalid indexed response");
                    for (size_t k = 0; k < block.size(); ++k)
                        fields[k].push_back(offset && k % 2 == 0 ? block[k] + offset : block[k]);
                }
                if (!p_dof_counts.empty())
                    offset += p_dof_counts[i];
            }
            TORCH_CHECK_VALUE(!fields.empty(), "Cannot assemble COO entries without an active block");
            std::vector<Tensor> result;
            for (const auto &field : fields)
                result.push_back(at::cat(field, field.front().dim() - 1));
            return result;
        }

        /// Adds scalar element capacities or energies in element registration order.
        /// @param[in] p_like Reference tensor for an empty part's scalar zero.
        /// @param[in] p_terms Differentiable scalar values in element order.
        /// @return Total contribution to the part.
        Tensor total_energy(const Tensor &p_like, at::TensorList p_terms)
        {
            auto energy = p_like.new_zeros({});
            for (const auto &term : p_terms)
                energy = energy + term;
            return energy;
        }

        /// Collects display triangles or the circumferential nodes in the public surface ordering.
        Tensor display_faces(const Tensor &p_cells, bool p_perimeter)
        {
            const auto width = p_cells.size(1);
            if (p_perimeter)
            {
                if (width == 3 || width == 4) return p_cells;
                TORCH_CHECK_VALUE(width == 6 || width == 8, "Unsupported surface width");
                const auto corner = at::arange(width/2,p_cells.options().dtype(at::kLong));
                return p_cells.index_select(1,at::stack({corner,corner+width/2},1).flatten());
            }
            if (width == 3) return p_cells;
            std::vector<Tensor> blocks;
            for (const auto &face : reference_cell(surface_name(width)).m_faces)
                blocks.push_back(p_cells.index_select(1,at::tensor(face,p_cells.options().dtype(at::kLong))));
            return at::cat(blocks,0);
        }

        TORCH_LIBRARY_FRAGMENT(torchfea, m)
        {
#define TORCHFEA_ELEMENT_OP(name, fn)                                                                        \
    m.def(name, torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(fn)))
            TORCHFEA_ELEMENT_OP("quadratic_mesh", quadratic_mesh);
            TORCHFEA_ELEMENT_OP("select_faces", select_faces);
            TORCHFEA_ELEMENT_OP("exterior_faces", exterior_faces);
            TORCHFEA_ELEMENT_OP("merge_surface_cells", merge_surface_cells);
            TORCHFEA_ELEMENT_OP("quadrature_positions", quadrature_positions);
            TORCHFEA_ELEMENT_OP("surface_jacobian", surface_jacobian);
            TORCHFEA_ELEMENT_OP("material_invariants", material_invariants);
            TORCHFEA_ELEMENT_OP("sum_regions", sum_regions);
            TORCHFEA_ELEMENT_OP("material_response", material_response);
            TORCHFEA_ELEMENT_OP("solid_stiffness", solid_stiffness);
            TORCHFEA_ELEMENT_OP("global_response", global_response);
            TORCHFEA_ELEMENT_OP("integrate_field", integrate_field);
            TORCHFEA_ELEMENT_OP("collect_entries", collect_entries);
            TORCHFEA_ELEMENT_OP("display_faces", display_faces);
            TORCHFEA_ELEMENT_OP("part_energy", total_energy);
            TORCHFEA_ELEMENT_OP("solid_positions", solid_positions);
            TORCHFEA_ELEMENT_OP("local_displacement", local_displacement);
            TORCHFEA_ELEMENT_OP("material_rows", material_rows);
            TORCHFEA_ELEMENT_OP("solid_volume", solid_volume);
            TORCHFEA_ELEMENT_OP("cell_data", cell_data);
            TORCHFEA_ELEMENT_OP("cell_derivative", differentiate);
            TORCHFEA_ELEMENT_OP("cell_coefficients", coefficients);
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
