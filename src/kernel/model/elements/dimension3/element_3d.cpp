#include "model/elements/dimension3/element_3d.h"

#include "detail/element_label_rows.h"
#include "detail/tensor_graph.h"

#include <algorithm>
#include <c10/util/hash.h>
#include <stdexcept>
#include <unordered_map>

namespace torchfea
{
    using torch::indexing::Slice;
    void Element3D::_pre_load_gaussian(const torch::Tensor &p_nodes)
    {
        const std::shared_lock lock(this->m_cls.m_mutex);
        // Reference data is shared across models and is not moved by change_device.
        // Use local handles matching the geometry instead of changing the shared tables.
        const auto coordinates = this->m_cls.m_gaussian_coordinates.to(p_nodes);
        const auto shape0 = this->m_cls.m_shape_function[0].to(p_nodes);
        const auto shape1 = this->m_cls.m_shape_function[1].to(p_nodes);
        const auto shape2 = this->m_cls.m_shape_function[2].to(p_nodes);
        const auto weight_ref = this->m_cls.m_gaussian_weight_ref.to(p_nodes);
        const auto pp = this->_get_interpolation_coordinates(coordinates);
        auto det_Jacobian = torch::zeros({this->m_cls.m_num_gaussian, this->m_elems.size(0)},
                                         p_nodes.options());
        const auto elem_now = this->m_elems;
        auto Jacobian = torch::zeros({this->m_cls.m_num_gaussian, elem_now.size(0), 3, 3},
                                     p_nodes.options());
        const auto shape1_gaussian = torch::einsum("gb, mab->gma", {pp, shape1});
        for (int64_t i = 0; i < this->m_cls.m_num_nodes_per_elem; ++i)
        {
            Jacobian += torch::einsum("gm,ei->geim", {shape1_gaussian.index({Slice(), Slice(), i}),
                                                      p_nodes.index({elem_now.index({Slice(), i})})});
        }
        det_Jacobian = Jacobian.det();
        const auto inv_Jacobian = Jacobian.inverse();
        this->m_shape_function_d1_gaussian = torch::einsum("gemi,gma->geia", {inv_Jacobian, shape1_gaussian});
        this->m_shape_function_d0_gaussian =
            torch::einsum("ab, gb->ga", {shape0, pp}).unsqueeze(1);
        this->m_gaussian_weight =
            torch::einsum("ge, g->ge", {det_Jacobian, weight_ref});
        const auto shape2_gaussian = torch::einsum("gb,mnab->gmna", {pp, shape2});
        auto Jacobian2 = torch::zeros({this->m_cls.m_num_gaussian, this->m_elems.size(0), 3, 3, 3},
                                      p_nodes.options());
        for (int64_t i = 0; i < this->m_cls.m_num_nodes_per_elem; ++i)
        {
            Jacobian2 +=
                torch::einsum("gmn,ei->geimn", {shape2_gaussian.index({Slice(), Slice(), Slice(), i}),
                                                p_nodes.index({elem_now.index({Slice(), i})})});
        }
        const auto inv_Jacobian2 = -torch::einsum("gemj,gepk,genl,gejnp->gemlk",
                                                  {inv_Jacobian, inv_Jacobian, inv_Jacobian, Jacobian2});
        this->m_shape_function_d2_gaussian =
            torch::einsum("gemi, genj,gmna->geija", {inv_Jacobian, inv_Jacobian, shape2_gaussian}) +
            torch::einsum("gemij, gma->geija", {inv_Jacobian2, shape1_gaussian});
        this->m_dNW =
            torch::einsum("geia,ge->geia", {this->m_shape_function_d1_gaussian, this->m_gaussian_weight});
    }
    torch::Tensor Element3D::_shape_function_derivative(const torch::Tensor &p_shape_function, int p_ind)
    {
        auto result = torch::zeros_like(p_shape_function);
        if (p_ind == 0)
        {
            result.index({Slice(), 0}) = p_shape_function.index({Slice(), 1});
            if (p_shape_function.size(1) > 4)
            {
                result.index({Slice(), 2}) = p_shape_function.index({Slice(), 4});
                result.index({Slice(), 3}) = p_shape_function.index({Slice(), 6});
            }
            if (p_shape_function.size(1) > 7)
            {
                result.index({Slice(), 1}) = 2 * p_shape_function.index({Slice(), 7});
            }
            if (p_shape_function.size(1) > 10)
            {
                result.index({Slice(), 4}) = 2 * p_shape_function.index({Slice(), 10});
                result.index({Slice(), 8}) = p_shape_function.index({Slice(), 11});
                result.index({Slice(), 9}) = p_shape_function.index({Slice(), 14});
                result.index({Slice(), 6}) = 2 * p_shape_function.index({Slice(), 15});
                result.index({Slice(), 5}) = p_shape_function.index({Slice(), 16});
            }
            if (p_shape_function.size(1) > 17)
            {
                result.index({Slice(), 7}) = 3 * p_shape_function.index({Slice(), 17});
            }
        }
        if (p_ind == 1)
        {
            result.index({Slice(), 0}) = p_shape_function.index({Slice(), 2});
            if (p_shape_function.size(1) > 4)
            {
                result.index({Slice(), 1}) = p_shape_function.index({Slice(), 4});
                result.index({Slice(), 3}) = p_shape_function.index({Slice(), 5});
            }
            if (p_shape_function.size(1) > 7)
            {
                result.index({Slice(), 2}) = 2 * p_shape_function.index({Slice(), 8});
            }
            if (p_shape_function.size(1) > 10)
            {
                result.index({Slice(), 7}) = p_shape_function.index({Slice(), 10});
                result.index({Slice(), 4}) = 2 * p_shape_function.index({Slice(), 11});
                result.index({Slice(), 5}) = 2 * p_shape_function.index({Slice(), 12});
                result.index({Slice(), 9}) = p_shape_function.index({Slice(), 13});
                result.index({Slice(), 6}) = p_shape_function.index({Slice(), 16});
            }
            if (p_shape_function.size(1) > 17)
            {
                result.index({Slice(), 8}) = 3 * p_shape_function.index({Slice(), 18});
            }
        }
        if (p_ind == 2)
        {
            result.index({Slice(), 0}) = p_shape_function.index({Slice(), 3});
            if (p_shape_function.size(1) > 4)
            {
                result.index({Slice(), 1}) = p_shape_function.index({Slice(), 6});
                result.index({Slice(), 2}) = p_shape_function.index({Slice(), 5});
            }
            if (p_shape_function.size(1) > 7)
            {
                result.index({Slice(), 3}) = 2 * p_shape_function.index({Slice(), 9});
            }
            if (p_shape_function.size(1) > 10)
            {
                result.index({Slice(), 8}) = p_shape_function.index({Slice(), 12});
                result.index({Slice(), 5}) = 2 * p_shape_function.index({Slice(), 13});
                result.index({Slice(), 6}) = 2 * p_shape_function.index({Slice(), 14});
                result.index({Slice(), 7}) = p_shape_function.index({Slice(), 15});
                result.index({Slice(), 4}) = p_shape_function.index({Slice(), 16});
            }
            if (p_shape_function.size(1) > 17)
            {
                result.index({Slice(), 9}) = 3 * p_shape_function.index({Slice(), 19});
            }
        }
        return result;
    }
    torch::Tensor Element3D::_get_interpolation_coordinates(const torch::Tensor &p_nodes) const
    {
        auto pp = torch::zeros({this->m_cls.m_num_gaussian, this->m_cls.m_shape_function[0].size(1)},
                               p_nodes.options());
        pp.index({Slice(), 0}) = 1;
        pp.index({Slice(), 1}) = p_nodes.index({Slice(), 0});
        pp.index({Slice(), 2}) = p_nodes.index({Slice(), 1});
        pp.index({Slice(), 3}) = p_nodes.index({Slice(), 2});
        if (this->m_cls.m_shape_function[0].size(1) > 4)
        {
            pp.index({Slice(), 4}) = p_nodes.index({Slice(), 0}) * p_nodes.index({Slice(), 1});
            pp.index({Slice(), 5}) = p_nodes.index({Slice(), 1}) * p_nodes.index({Slice(), 2});
            pp.index({Slice(), 6}) = p_nodes.index({Slice(), 2}) * p_nodes.index({Slice(), 0});
        }
        if (this->m_cls.m_shape_function[0].size(1) > 7)
        {
            pp.index({Slice(), 7}) = p_nodes.index({Slice(), 0}).pow(2);
            pp.index({Slice(), 8}) = p_nodes.index({Slice(), 1}).pow(2);
            pp.index({Slice(), 9}) = p_nodes.index({Slice(), 2}).pow(2);
        }
        if (this->m_cls.m_shape_function[0].size(1) > 10)
        {
            pp.index({Slice(), 10}) = p_nodes.index({Slice(), 0}).pow(2) * p_nodes.index({Slice(), 1});
            pp.index({Slice(), 11}) = p_nodes.index({Slice(), 1}).pow(2) * p_nodes.index({Slice(), 0});
            pp.index({Slice(), 12}) = p_nodes.index({Slice(), 1}).pow(2) * p_nodes.index({Slice(), 2});
            pp.index({Slice(), 13}) = p_nodes.index({Slice(), 2}).pow(2) * p_nodes.index({Slice(), 1});
            pp.index({Slice(), 14}) = p_nodes.index({Slice(), 2}).pow(2) * p_nodes.index({Slice(), 0});
            pp.index({Slice(), 15}) = p_nodes.index({Slice(), 0}).pow(2) * p_nodes.index({Slice(), 2});
            pp.index({Slice(), 16}) =
                p_nodes.index({Slice(), 0}) * p_nodes.index({Slice(), 1}) * p_nodes.index({Slice(), 2});
        }
        if (this->m_cls.m_shape_function[0].size(1) > 17)
        {
            pp.index({Slice(), 17}) = p_nodes.index({Slice(), 0}).pow(3);
            pp.index({Slice(), 18}) = p_nodes.index({Slice(), 1}).pow(3);
            pp.index({Slice(), 19}) = p_nodes.index({Slice(), 2}).pow(3);
        }
        return pp;
    }
    torch::Tensor Element3D::get_gaussian_points(const torch::Tensor &p_nodes) const
    {
        const std::shared_lock lock(this->m_cls.m_mutex);
        const auto coordinates = this->m_cls.m_gaussian_coordinates.to(p_nodes);
        const auto shape0 = this->m_cls.m_shape_function[0].to(p_nodes);
        const auto pp = this->_get_interpolation_coordinates(coordinates);
        const auto shapeFun0 = torch::einsum("ab, gb->ga", {shape0, pp});
        auto gaussian_position = torch::zeros({this->m_cls.m_num_gaussian, this->m_elems.size(0), 3},
                                              p_nodes.options());
        for (int64_t i = 0; i < this->m_elems.size(1); ++i)
        {
            gaussian_position =
                gaussian_position +
                torch::einsum("g,eI->geI", {shapeFun0.index({Slice(), i}),
                                            p_nodes.index({this->m_elems.index({Slice(), i})})});
        }
        return gaussian_position.to(p_nodes.device());
    }
    torch::Tensor Element3D::get_deformation_gradient(const torch::Tensor &p_U) const
    {
        auto Ugrad = torch::zeros({this->m_cls.m_num_gaussian, this->m_elems.size(0), 3, 3},
                                  torch::TensorOptions().device(p_U.device()));
        for (int64_t i = 0; i < this->m_cls.m_num_nodes_per_elem; ++i)
        {
            Ugrad = Ugrad +
                    torch::einsum("gki,kI->gkIi",
                                  {this->m_shape_function_d1_gaussian.index({Slice(), Slice(), Slice(), i}),
                                   p_U.index({this->m_elems.index({Slice(), i})})});
        }
        auto F = Ugrad.clone();
        F.index({Slice(), Slice(), 0, 0}) += 1;
        F.index({Slice(), Slice(), 1, 1}) += 1;
        F.index({Slice(), Slice(), 2, 2}) += 1;
        return F;
    }

    torch::Tensor Element3D::get_first_piola_stress(const torch::Tensor &p_U) const
    {
        return this->components_Solid(p_U).first.transpose(-1, -2);
    }

    torch::Tensor Element3D::get_cauchy_stress(const torch::Tensor &p_U) const
    {
        const auto deformation_gradient = this->get_deformation_gradient(p_U);
        const auto determinant = deformation_gradient.det();
        if ((determinant <= 0).any().item<bool>())
        {
            throw std::invalid_argument("Cauchy stress requires positive deformation determinants.");
        }
        const auto first_piola = this->get_first_piola_stress(p_U);
        return torch::matmul(first_piola, deformation_gradient.transpose(-1, -2)) /
               determinant.unsqueeze(-1).unsqueeze(-1);
    }

    void Element3D::init_subclass(ElementClassData &p_cls)
    {
        if (!p_cls.m_shape_function.empty())
        {
            p_cls.m_shape_function[0] =
                p_cls.m_shape_function[0].to(torch::kCPU).to(c10::get_default_dtype_as_scalartype());
            p_cls.m_shape_function.push_back(
                torch::stack({_shape_function_derivative(p_cls.m_shape_function[0], 0),
                              _shape_function_derivative(p_cls.m_shape_function[0], 1),
                              _shape_function_derivative(p_cls.m_shape_function[0], 2)},
                             0)
                    .to(torch::kCPU)
                    .to(c10::get_default_dtype_as_scalartype()));
            p_cls.m_shape_function.push_back(
                torch::zeros({3, 3, p_cls.m_shape_function[0].size(0), p_cls.m_shape_function[0].size(1)}));
            for (int i = 0; i < 3; ++i)
            {
                for (int j = 0; j < 3; ++j)
                {
                    p_cls.m_shape_function[2][i][j] =
                        _shape_function_derivative(p_cls.m_shape_function[1][i], j)
                            .to(torch::kCPU)
                            .to(c10::get_default_dtype_as_scalartype());
                }
            }
        }
    }

    Element3D::Element3D(torch::Tensor p_elems_index, torch::Tensor p_elems, ElementClassData &p_cls)
        : Element3D(p_elems_index, p_elems, p_cls, std::unique_lock(p_cls.m_mutex))
    {
    }

    Element3D::Element3D(torch::Tensor p_elems_index, torch::Tensor p_elems, ElementClassData &p_cls,
                           std::unique_lock<std::shared_mutex> p_lock)
        : BaseElement(p_elems_index, p_elems, p_cls)
    {
        if (!this->m_cls.m_shape_function.empty())
        {
            this->m_cls.m_shape_function[0] = this->m_cls.m_shape_function[0]
                                                  .to(p_elems.device())
                                                  .to(c10::get_default_dtype_as_scalartype());
            this->m_cls.m_shape_function.push_back(
                torch::stack({_shape_function_derivative(this->m_cls.m_shape_function[0], 0),
                              _shape_function_derivative(this->m_cls.m_shape_function[0], 1),
                              _shape_function_derivative(this->m_cls.m_shape_function[0], 2)},
                             0)
                    .to(p_elems.device())
                    .to(c10::get_default_dtype_as_scalartype()));
            this->m_cls.m_shape_function.push_back(torch::zeros(
                {3, 3, this->m_cls.m_shape_function[0].size(0), this->m_cls.m_shape_function[0].size(1)},
                torch::TensorOptions().device(p_elems.device())));
            for (int i = 0; i < 3; ++i)
            {
                for (int j = 0; j < 3; ++j)
                {
                    this->m_cls.m_shape_function[2][i][j] =
                        _shape_function_derivative(this->m_cls.m_shape_function[1][i], j)
                            .to(p_elems.device())
                            .to(c10::get_default_dtype_as_scalartype());
                }
            }
        }
    }

    void Element3D::initialize(const torch::Tensor &p_nodes)
    {
        this->BaseElement::initialize(p_nodes);
        this->_pre_load_gaussian(p_nodes);
        this->_initialize_assembly_indices(p_nodes);
    }

    void Element3D::_initialize_assembly_indices(const torch::Tensor &p_nodes)
    {
        constexpr int64_t dim = 3;
        const auto elems = this->m_elems.to(torch::kCPU, torch::kLong).resolve_neg().contiguous();
        const auto num_local = this->m_cls.m_num_nodes_per_elem;
        TORCH_CHECK(elems.dim() == 2 && elems.size(1) == num_local, "Unexpected solid element connectivity shape");
        const auto num_elems = elems.size(0);
        const auto num_nodes = p_nodes.size(0);
        const auto connectivity = elems.const_data_ptr<int64_t>();

        // Each connected node pair contributes a dense 3 x 3 block.
        std::vector<std::vector<int64_t>> neighbors(num_nodes);
        for (int64_t e = 0; e < num_elems; ++e)
        {
            const auto cell = connectivity + e * num_local;
            for (int64_t a = 0; a < num_local; ++a)
            {
                TORCH_CHECK(cell[a] >= 0 && cell[a] < num_nodes, "Solid element node index out of range");
                auto &row = neighbors[cell[a]];
                row.insert(row.end(), cell, cell + num_local);
            }
        }

        std::vector<int64_t> row_start(num_nodes + 1, 0);
        for (int64_t node = 0; node < num_nodes; ++node)
        {
            auto &row = neighbors[node];
            std::sort(row.begin(), row.end());
            row.erase(std::unique(row.begin(), row.end()), row.end());
            row_start[node + 1] = row_start[node] + dim * dim * static_cast<int64_t>(row.size());
        }

        const auto indices_matrix = torch::empty({2, row_start.back()}, elems.options());
        const auto matrix_rows = indices_matrix[0].mutable_data_ptr<int64_t>();
        const auto matrix_cols = indices_matrix[1].mutable_data_ptr<int64_t>();
        for (int64_t node = 0; node < num_nodes; ++node)
        {
            auto slot = row_start[node];
            for (int64_t i = 0; i < dim; ++i)
            {
                for (const auto neighbor : neighbors[node])
                {
                    for (int64_t j = 0; j < dim; ++j, ++slot)
                    {
                        matrix_rows[slot] = dim * node + i;
                        matrix_cols[slot] = dim * neighbor + j;
                    }
                }
            }
        }

        // Match Relement[a,i,e] and Ka_element[a,i,b,j,e] before scatter_add.
        const auto indices_force = torch::empty({num_local, dim, num_elems}, elems.options());
        const auto local_dofs = dim * num_local;
        const auto index_matrix_coalesce = torch::empty({local_dofs, local_dofs, num_elems}, elems.options());
        const auto force = indices_force.mutable_data_ptr<int64_t>();
        const auto coalesce = index_matrix_coalesce.mutable_data_ptr<int64_t>();
        for (int64_t a = 0; a < num_local; ++a)
        {
            for (int64_t e = 0; e < num_elems; ++e)
            {
                const auto cell = connectivity + e * num_local;
                const auto node = cell[a];
                const auto &row = neighbors[node];
                const auto row_stride = dim * static_cast<int64_t>(row.size());
                for (int64_t i = 0; i < dim; ++i)
                {
                    force[(dim * a + i) * num_elems + e] = dim * node + i;
                }
                for (int64_t b = 0; b < num_local; ++b)
                {
                    const auto column = std::lower_bound(row.begin(), row.end(), cell[b]) - row.begin();
                    const auto first = row_start[node] + dim * column;
                    for (int64_t i = 0; i < dim; ++i)
                    {
                        const auto local_pair = (dim * a + i) * local_dofs + dim * b;
                        const auto entries = coalesce + local_pair * num_elems + e;
                        for (int64_t j = 0; j < dim; ++j)
                        {
                            entries[j * num_elems] = first + i * row_stride + j;
                        }
                    }
                }
            }
        }
        this->m_indices_matrix = indices_matrix.to(p_nodes.device());
        this->m_index_matrix_coalesce = index_matrix_coalesce.flatten().to(p_nodes.device());
        this->m_indices_force = indices_force.flatten().to(p_nodes.device(), this->m_elems.scalar_type());
    }

    torch::Tensor Element3D::get_potential_energy_density(const torch::Tensor &p_U) const
    {
        const auto F = this->get_deformation_gradient(p_U);
        auto W = torch::zeros({this->m_cls.m_num_gaussian, this->m_elems.size(0)}, F.options());
        for (const auto &[mat_now, element_indices] : this->_iter_material_contributions())
        {
            if (!element_indices.defined())
            {
                W = W + mat_now->strain_energy_density_C3(F);
                continue;
            }
            const auto indices = element_indices.to(F.device(), torch::kLong);
            const auto contribution = mat_now->strain_energy_density_C3(F.index({Slice(), indices}));
            W = W + torch::zeros_like(W).index_copy(1, indices, contribution);
        }
        return W;
    }

    torch::Tensor Element3D::potential_Energy(const torch::Tensor &p_RGC,
                                               const torch::Tensor &p_rotation_matrix) const
    {
        auto U = p_RGC;
        if (p_rotation_matrix.defined())
        {
            U = torch::einsum("ij,aj->ai", {p_rotation_matrix.t(), U});
        }
        const auto W = this->get_potential_energy_density(U);
        const auto Ea = torch::einsum("ge,ge->", {W, this->m_gaussian_weight});
        return Ea;
    }

    std::vector<torch::Tensor> Element3D::_get_EpdUe_EpdUe2(const torch::Tensor &p_U,
                                                             const bool p_if_onlyforce) const
    {
        const auto [s, C] = this->components_Solid(p_U);
        const auto Relement = torch::einsum("geij,geia->aje", {s, this->m_dNW});
        if (p_if_onlyforce)
        {
            return {Relement};
        }
        const auto Ka_element =
            torch::einsum("geijkl,gelb,geia->ajbke", {C, this->m_shape_function_d1_gaussian, this->m_dNW});
        return {Relement, Ka_element};
    }

    std::vector<torch::Tensor> Element3D::structural_Force(const torch::Tensor &p_RGC,
                                                            const torch::Tensor &p_rotation_matrix,
                                                            const bool p_if_onlyforce) const
    {
        auto U = p_RGC;
        if (p_rotation_matrix.defined())
        {
            U = torch::einsum("ij,aj->ai", {p_rotation_matrix.t(), U});
        }
        const auto result = this->_get_EpdUe_EpdUe2(U, p_if_onlyforce);
        if (p_if_onlyforce)
        {
            auto Relement = result[0];
            if (p_rotation_matrix.defined())
            {
                Relement = torch::einsum("mj,aje->ame", {p_rotation_matrix, Relement});
            }
            return {this->m_indices_force, Relement.flatten()};
        }
        torch::Tensor Relement;
        torch::Tensor Ka_element;
        if (p_rotation_matrix.defined())
        {
            Relement = torch::einsum("mj,aje->ame", {p_rotation_matrix, result[0]});
            Ka_element =
                torch::einsum("mj,ajbke,nk->ambne", {p_rotation_matrix, result[1], p_rotation_matrix});
        }
        else
        {
            Relement = result[0];
            Ka_element = result[1];
        }
        const auto values =
            torch::zeros({this->m_indices_matrix.size(1)}, torch::TensorOptions().device(U.device()))
                .scatter_add(0, this->m_index_matrix_coalesce, Ka_element.flatten());
        return {this->m_indices_force, Relement.flatten(), this->m_indices_matrix, values};
    }

    std::pair<torch::Tensor, torch::Tensor> Element3D::components_Solid(const torch::Tensor &p_U) const
    {
        const auto F = this->get_deformation_gradient(p_U);
        const auto invF = F.inverse();
        const auto J = F.det();
        const auto Jneg = J.pow(-2.0 / 3);
        const auto I1 = F.pow(2).sum({-1, -2}) * Jneg;
        auto s = torch::zeros_like(F);
        auto C = torch::zeros({s.size(0), s.size(1), 3, 3, 3, 3}, F.options());
        for (const auto &[mat_now, element_indices] : this->_iter_material_contributions())
        {
            if (!element_indices.defined())
            {
                const auto [s_now, C_now] = mat_now->material_Constitutive_C3(F, J, Jneg, invF, I1);
                s = s + s_now;
                C = C + C_now;
                continue;
            }
            const auto indices = element_indices.to(F.device(), torch::kLong);
            const auto [s_now, C_now] = mat_now->material_Constitutive_C3(
                F.index({Slice(), indices}), J.index({Slice(), indices}), Jneg.index({Slice(), indices}),
                invF.index({Slice(), indices}), I1.index({Slice(), indices}));
            s = s.index_add(1, indices, s_now);
            C = C.index_add(1, indices, C_now);
        }
        return {s, C};
    }

    torch::Tensor Element3D::get_volumn(const torch::Tensor &p_U) const
    {
        if (!p_U.defined())
        {
            return this->m_gaussian_weight.sum();
        }
        else
        {
            const auto F = this->get_deformation_gradient(p_U);
            const auto J = F.det();
            return (this->m_gaussian_weight * J).sum();
        }
    }

    torch::Tensor Element3D::set_required_DoFs(torch::Tensor p_RGC_remain_index) const
    {
        p_RGC_remain_index.index_fill_(0, this->m_elems.flatten().to(p_RGC_remain_index.device(), torch::kLong), true);
        return p_RGC_remain_index;
    }

    std::vector<std::pair<torch::Tensor, int64_t>> Element3D::extract_boundary_surface_set() const
    {
        const auto elems = this->m_elems.to(torch::kCPU, torch::kLong);
        const auto &face_defs = this->m_cls.m_surfaceid_map;
        const auto num_surfaces = this->m_cls.m_num_surfaces;
        const auto num_elems = elems.size(0);
        auto exterior = torch::zeros({num_surfaces, num_elems}, torch::kBool);
        auto *exterior_data = exterior.data_ptr<bool>();
        std::unordered_map<std::vector<int64_t>, int64_t, c10::hash<std::vector<int64_t>>> first_face;
        for (int64_t sfidx = 0; sfidx < num_surfaces; ++sfidx)
        {
            const auto &columns = face_defs.at(sfidx);
            const auto face_nodes = elems.index({Slice(), torch::tensor(columns, torch::kLong)}).contiguous();
            const auto *nodes = face_nodes.const_data_ptr<int64_t>();
            std::vector<int64_t> key(columns.size());
            for (int64_t elemidx = 0; elemidx < num_elems; ++elemidx)
            {
                std::copy_n(nodes + elemidx * key.size(), key.size(), key.begin());
                std::sort(key.begin(), key.end());
                const auto [first, inserted] = first_face.try_emplace(key, sfidx * num_elems + elemidx);
                // The first occurrence is exterior only until another element shares the face.
                exterior_data[first->second] = inserted;
            }
        }
        std::vector<std::pair<torch::Tensor, int64_t>> surface_sets;
        for (int64_t sfidx = 0; sfidx < num_surfaces; ++sfidx)
        {
            const auto surf_now = torch::nonzero(exterior[sfidx]).flatten();
            if (surf_now.numel())
            {
                surface_sets.emplace_back(surf_now, sfidx);
            }
        }
        return surface_sets;
    }
    std::vector<std::shared_ptr<BaseSurface>> Element3D::extract_surface(
        const int64_t p_surface_ind, const torch::Tensor &p_elems_ind) const
    {
        const auto index_now = detail::element_label_rows(this->m_elems_index, p_elems_ind);
        if (index_now.size(0) == 0)
        {
            return {};
        }
        if (p_surface_ind >= 0 && p_surface_ind < this->m_cls.m_num_surfaces)
        {
            const auto face_elems =
                this->m_elems.index({index_now.unsqueeze(1),
                                     torch::tensor(this->m_cls.m_surfaceid_map.at(p_surface_ind), torch::kLong)});
            return {initialize_surfaces(face_elems)};
        }
        else
        {
            throw std::invalid_argument("Surface index " + std::to_string(p_surface_ind) +
                                        " not found in surfaceid_map.");
        }
    }
    void Element3D::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->BaseElement::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_shape_function_d2_gaussian);
        p_graph.detach(this->m_shape_function_d1_gaussian);
        p_graph.detach(this->m_shape_function_d0_gaussian);
        p_graph.detach(this->m_indices_matrix);
        p_graph.detach(this->m_indices_force);
        p_graph.detach(this->m_index_matrix_coalesce);
        p_graph.detach(this->m_dNW);
        p_graph.detach(this->m_dNdNW);
    }
} // namespace torchfea
