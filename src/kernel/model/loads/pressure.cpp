#include "model/loads/pressure.h"
#include "bindings/mesh_builder.h"
#include "model/assembly.h"
#include "model/elements/dimension3/surfaces/basesurface.h"
#include "model/part.h"
#include <algorithm>
#include <stdexcept>

namespace torchfea
{
    Pressure::Pressure(std::string p_instance_name, std::string p_surface_set, Tensor p_pressure)
        : ContinuousLoad(std::move(p_pressure)), m_instance_name(std::move(p_instance_name)), m_surface_set(std::move(p_surface_set))
    {
    }

    void Pressure::validate_target(const PlacedMesh &p_part, size_t) const
    {
        if (!p_part.m_surfaces.contains(p_part.table_name(this->m_instance_name, this->m_surface_set)))
            throw std::invalid_argument("Unknown load target " + this->m_surface_set);
    }

    void Pressure::mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const
    {
        const auto &faces = p_part.m_surface_cells.at(p_part.table_name(this->m_instance_name, this->m_surface_set));
        for (const auto &[width, indices] : faces)
            for (const int node : indices)
                std::fill_n(p_active.begin() + 3 * node, 3, true);
    }

    void Pressure::initialize(const Assembly &p_assembly)
    {
        const auto &part = p_assembly.placed_mesh();
        const auto &reference = p_assembly.reference_nodes();
        const auto &faces = part.m_surface_cells.at(part.table_name(this->m_instance_name, this->m_surface_set));
        const auto axes = at::arange(3, reference.options().dtype(at::kLong));
        this->m_load_index = p_assembly.instance_RGC_index(this->m_instance_name);
        this->m_instance_start = p_assembly.index_start(this->m_load_index);
        std::vector<Tensor> indices_force;
        this->m_surface_element.clear();
        this->m_surface_element.reserve(faces.size());
        for (const auto &[face_width, indices] : faces)
        {
            const auto nodes = at::tensor(indices, at::kLong).view({-1, face_width}).to(reference.device());
            const auto dofs = 3 * nodes.unsqueeze(-1) + axes;
            indices_force.push_back(dofs.flatten());
            this->m_surface_element.push_back({dofs - this->m_instance_start, reference.index({nodes}),
                                       Pressure::prepare_quadrature(face_width, reference.device())});
        }
        this->m_Vdot_indices = indices_force.empty() ? at::empty({0}, axes.options()) : at::cat(indices_force);
    }

    std::vector<Tensor> Pressure::_get_stiffness(at::TensorList p_RGC, bool p_if_onlyforce) const
    {
        const bool p_tangent = !p_if_onlyforce;
        const auto displacement = p_RGC.at(this->m_load_index).flatten();
        std::vector<Tensor> residual_values;
        std::vector<Tensor> tangent_rows, tangent_columns, tangent_values;
        for (const auto &group : this->m_surface_element)
        {
            // Limit the dense quadrature intermediates for surface tangents.
            constexpr int64_t tangent_batch_size = 4096;
            const auto face_count = group.m_dofs.size(0);
            const auto batch_size = p_tangent ? tangent_batch_size : face_count;
            for (int64_t first_face = 0; first_face < face_count; first_face += batch_size)
            {
                const auto count = std::min(batch_size, face_count - first_face);
                const auto dofs = group.m_dofs.narrow(0, first_face, count);
                const auto positions = group.m_reference_positions.narrow(0, first_face, count) + displacement.index({dofs});
                const auto response = Pressure::evaluate_faces(positions, group.m_quadrature, true, p_tangent);
                residual_values.push_back(response.m_residual.flatten());
                if (!p_tangent)
                    continue;
                const auto face_dofs = dofs.flatten(1) + this->m_instance_start;
                const auto width = face_dofs.size(1);
                const auto rows = face_dofs.unsqueeze(2).expand({-1, -1, width});
                tangent_rows.push_back(rows.flatten());
                tangent_columns.push_back(rows.transpose(1, 2).flatten());
                tangent_values.push_back(response.m_tangent.flatten());
            }
        }
        if (residual_values.empty())
            return {};

        const auto pressure = this->m_parameters[0];
        const auto Vdot_values = -pressure * at::cat(residual_values);
        if (p_if_onlyforce)
            return {this->m_Vdot_indices, Vdot_values};
        return {this->m_Vdot_indices, Vdot_values, at::stack({at::cat(tangent_rows), at::cat(tangent_columns)}),
                -pressure * at::cat(tangent_values)};
    }

    Tensor Pressure::_get_potential_energy(at::TensorList p_RGC) const
    {
        const auto displacement = p_RGC.at(this->m_load_index).flatten();
        auto V = displacement.narrow(0, 0, 0).sum();
        for (const auto &group : this->m_surface_element)
        {
            const auto positions = group.m_reference_positions + displacement.index({group.m_dofs});
            V = V + Pressure::evaluate_faces(positions, group.m_quadrature, false, false).m_energy.sum();
        }
        return -this->m_parameters[0] * V;
    }

    Pressure::FaceEvaluation Pressure::evaluate_faces(const Tensor &p_positions, bool p_derivatives, bool p_tangent)
    {
        const auto quadrature = Pressure::prepare_quadrature(p_positions.size(1), p_positions.device());
        return Pressure::evaluate_faces(p_positions, quadrature, p_derivatives, p_tangent);
    }

    Pressure::FaceEvaluation Pressure::evaluate_faces(const Tensor &p_positions, const FaceQuadrature &p_quadrature,
                                                      bool p_derivatives, bool p_tangent)
    {
        if (!p_quadrature.m_mapping.defined())
            return Pressure::evaluate_triangles(p_positions, p_derivatives, p_tangent);

        const auto &mapping = p_quadrature.m_mapping;
        const auto &weights = p_quadrature.m_weights;
        const auto mapped = mapping.unsqueeze(1).matmul(p_positions);
        const auto a = mapped.select(2, 0), b = mapped.select(2, 1), c = mapped.select(2, 2);
        const auto bc = at::cross(b, c, -1);
        FaceEvaluation result;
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
            const auto response = Pressure::evaluate_faces(local, p_order > 0, p_order == 2);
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

    Serializable::Fields Pressure::_serialize() const
    {
        auto fields = this->BaseLoad::_serialize();
        fields.emplace("instance_name", this->m_instance_name);
        fields.emplace("surface_set", this->m_surface_set);
        return fields;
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

    Pressure::FaceEvaluation Pressure::evaluate_triangles(const Tensor &p_positions, bool p_derivatives,
                                                          bool p_tangent)
    {
        const auto first = p_positions.select(1, 0);
        const auto second = p_positions.select(1, 1);
        const auto third = p_positions.select(1, 2);
        const auto normal = at::cross(second, third, 1);
        FaceEvaluation response;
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
} // namespace torchfea
