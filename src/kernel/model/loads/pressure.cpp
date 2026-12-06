#include "model/loads/pressure.h"
#include "model/elements/dimension3/surfaces/base_surface.h"
#include "model/part.h"
#include <stdexcept>

namespace torchfea
{
    size_t Pressure::parameter_count() const
    {
        return 1;
    }

    void Pressure::validate_target(const Load &p_load, const Part &p_part, size_t) const
    {
        if (!p_part.m_surfaces.contains(p_part.table_name(p_load.m_instance, p_load.m_set)))
            throw std::invalid_argument("Unknown load target " + p_load.m_set);
    }

    void Pressure::mark_nodes(const Load &p_load, const Part &p_part, std::vector<bool> &p_active) const
    {
        const auto &faces = p_part.m_surface_cells.at(p_part.table_name(p_load.m_instance, p_load.m_set));
        for (const auto &[width, indices] : faces)
            for (const int node : indices)
                p_active[node] = true;
    }

    void Pressure::initialize(const Load &p_load, const Part &p_part, const Tensor &p_reference)
    {
        const auto &faces = p_part.m_surface_cells.at(p_part.table_name(p_load.m_instance, p_load.m_set));
        m_nodal_cells.clear();
        m_quadrature.clear();
        for (const auto &[face_width, indices] : faces)
        {
            m_nodal_cells.push_back(at::tensor(indices, at::kLong).view({-1, face_width}).to(p_reference.device()));
            m_quadrature.push_back(prepare_quadrature(face_width, p_reference.device()));
        }
    }

    EnergyEvaluation Pressure::evaluate(const Tensor &p_positions, size_t p_group, int64_t,
                                         const Tensor &p_parameters, bool p_derivatives, bool p_tangent) const
    {
        auto response = evaluate_faces(p_positions, m_quadrature[p_group], p_derivatives, p_tangent);
        const auto pressure = p_parameters[0];
        response.m_energy = response.m_energy * pressure;
        if (p_derivatives)
        {
            response.m_residual = response.m_residual * pressure;
            if (p_tangent)
                response.m_tangent = response.m_tangent * pressure;
        }
        return response;
    }

    EnergyEvaluation Pressure::evaluate_triangles(const Tensor &p_positions, bool p_derivatives,
                                                   bool p_tangent)
    {
        const auto first = p_positions.select(1, 0);
        const auto second = p_positions.select(1, 1);
        const auto third = p_positions.select(1, 2);
        const auto normal = at::cross(second, third, 1);
        EnergyEvaluation response;
        response.m_energy = (first * normal).sum(1) / 6;
        if (p_derivatives)
        {
            // Differentiate the oriented triple product. This also works for a face through the origin.
            response.m_residual =
                at::cat({normal, at::cross(third, first, 1), at::cross(first, second, 1)}, 1) / 6;
            if (!p_tangent)
            {
                return response;
            }
            const auto cross_matrix = [](const Tensor &p_vector) {
                const auto x = p_vector.select(1, 0), y = p_vector.select(1, 1), z = p_vector.select(1, 2);
                const auto zero = at::zeros_like(x);
                return at::stack({zero, -z, y, z, zero, -x, -y, x, zero}, 1).view({-1, 3, 3});
            };
            const auto skew_first = cross_matrix(first), skew_second = cross_matrix(second),
                       skew_third = cross_matrix(third), zero = at::zeros_like(skew_first);
            response.m_tangent = at::cat({at::cat({zero, -skew_third, skew_second}, 2),
                                          at::cat({skew_third, zero, -skew_first}, 2),
                                          at::cat({-skew_second, skew_first, zero}, 2)},
                                         1) /
                                 6;
        }
        return response;
    }

    Pressure::FaceQuadrature Pressure::prepare_quadrature(int64_t p_face_width, at::Device p_device)
    {
        if (p_face_width == 3)
            return {};
        const auto &surface = reference_surface(surface_name(p_face_width));
        const auto [shape_values, shape_gradients] = surface.shape_functions();
        return {at::cat({shape_values.unsqueeze(1), shape_gradients}, 1).to(p_device),
                at::tensor(surface.reference().m_weights, at::kDouble).to(p_device) / 3};
    }

    EnergyEvaluation Pressure::evaluate_faces(const Tensor &p_positions, bool p_derivatives, bool p_tangent)
    {
        const auto quadrature = prepare_quadrature(p_positions.size(1), p_positions.device());
        return evaluate_faces(p_positions, quadrature, p_derivatives, p_tangent);
    }

    EnergyEvaluation Pressure::evaluate_faces(const Tensor &p_positions, const FaceQuadrature &p_quadrature,
                                              bool p_derivatives, bool p_tangent)
    {
        if (!p_quadrature.m_mapping.defined())
            return evaluate_triangles(p_positions, p_derivatives, p_tangent);

        const auto &mapping = p_quadrature.m_mapping;
        const auto &weights = p_quadrature.m_weights;
        const auto mapped = mapping.unsqueeze(1).matmul(p_positions);
        const auto a = mapped.select(2, 0), b = mapped.select(2, 1), c = mapped.select(2, 2);
        const auto bc = at::cross(b, c, -1);
        EnergyEvaluation result;
        result.m_energy = at::einsum("gei,gei,g->e", {a, bc, weights});
        if (!p_derivatives)
            return result;
        const auto cofactor = at::stack({bc, at::cross(c, a, -1), at::cross(a, b, -1)}, 2);
        result.m_residual = at::einsum("gma,gemi,g->eai", {mapping, cofactor, weights}).flatten(1);
        if (p_tangent)
        {
            // d(cofactor)_mi / d(mapped)_nj = eps_mnk eps_ijl mapped_kl.
            const auto identity = at::eye(3, p_positions.options());
            const auto epsilon = at::cross(identity.unsqueeze(1).expand({3, 3, 3}),
                                           identity.unsqueeze(0).expand({3, 3, 3}), 2);
            const auto local = at::einsum("mnk,gekl,ijl->geminj", {epsilon, mapped, epsilon});
            const auto directions = at::einsum("geminj,gnb->gemibj", {local, mapping});
            result.m_tangent =
                at::einsum("g,gma,gemibj->eaibj", {weights, mapping, directions})
                    .reshape({p_positions.size(0), 3 * p_positions.size(1), 3 * p_positions.size(1)});
        }
        return result;
    }

    std::vector<Tensor> Pressure::surface_response(const Tensor &p_positions, at::TensorList p_faces,
                                                   const Tensor &p_pressure, int64_t p_offset, int64_t p_order)
    {
        TORCH_CHECK_VALUE(p_order >= 0 && p_order <= 2, "Invalid pressure derivative order");
        auto energy = at::zeros({}, p_positions.options());
        std::vector<Tensor> rows, forces, matrices, values;
        for (const auto &indices : p_faces)
        {
            const auto width = indices.size(1);
            const auto nodes = indices.to(at::kLong);
            const auto local = p_positions.index({nodes});
            const auto response = evaluate_faces(local, p_order > 0, p_order == 2);
            if (!p_order)
            {
                energy -= p_pressure * response.m_energy.sum();
                continue;
            }
            const auto axes = at::arange(3, nodes.options()).view({1, 3, 1});
            const auto dofs = (3 * nodes.unsqueeze(1) + axes + p_offset).flatten(1);
            rows.push_back(dofs.flatten());
            forces.push_back(-p_pressure *
                             response.m_residual.view({-1, width, 3}).transpose(1, 2).flatten());
            if (p_order == 2)
            {
                const auto row = dofs.unsqueeze(2).expand({-1, -1, 3 * width});
                matrices.push_back(at::stack({row.flatten(), row.transpose(1, 2).flatten()}));
                values.push_back(
                    -p_pressure *
                    response.m_tangent.view({-1, width, 3, width, 3}).permute({0, 2, 1, 4, 3}).flatten());
            }
        }
        if (!p_order)
            return {energy};
        TORCH_CHECK_VALUE(!rows.empty(), "Empty pressure surface");
        std::vector<Tensor> result{at::cat(rows), at::cat(forces)};
        if (p_order == 2)
        {
            result.push_back(at::cat(matrices, 1));
            result.push_back(at::cat(values));
        }
        return result;
    }
} // namespace torchfea
