#include "model/elements/dimension3/element_3d.h"

#include "detail/tensor_graph.h"

#include <algorithm>
#include <map>

namespace torchfea
{
    using torch::indexing::Slice;
    void Element_3D::_pre_load_gaussian(const torch::Tensor &p_nodes)
    {
        const std::shared_lock lock(this->m_cls.m_mutex);
        const auto pp = this->_get_interpolation_coordinates(this->m_cls.m_gaussian_coordinates);
        auto det_Jacobian = torch::zeros({this->m_cls.m_num_gaussian, this->m_elems.size(0)},
                                         torch::TensorOptions().device(p_nodes.device()));
        const auto elem_now = this->m_elems;
        auto Jacobian = torch::zeros({this->m_cls.m_num_gaussian, elem_now.size(0), 3, 3},
                                     torch::TensorOptions().device(p_nodes.device()));
        const auto shape1_gaussian = torch::einsum("gb, mab->gma", {pp, this->m_cls.m_shape_function[1]});
        for (int64_t i = 0; i < this->m_cls.m_num_nodes_per_elem; ++i)
        {
            Jacobian += torch::einsum("gm,ei->geim", {shape1_gaussian.index({Slice(), Slice(), i}),
                                                      p_nodes.index({elem_now.index({Slice(), i})})});
        }
        det_Jacobian = Jacobian.det();
        const auto inv_Jacobian = Jacobian.inverse();
        this->m_shape_function_d1_gaussian = torch::einsum("gemi,gma->geia", {inv_Jacobian, shape1_gaussian});
        this->m_shape_function_d0_gaussian =
            torch::einsum("ab, gb->ga", {this->m_cls.m_shape_function[0], pp}).unsqueeze(1);
        this->m_gaussian_weight =
            torch::einsum("ge, g->ge", {det_Jacobian, this->m_cls.m_gaussian_weight_ref});
        const auto shape2_gaussian = torch::einsum("gb,mnab->gmna", {pp, this->m_cls.m_shape_function[2]});
        auto Jacobian2 = torch::zeros({this->m_cls.m_num_gaussian, this->m_elems.size(0), 3, 3, 3},
                                      torch::TensorOptions().device(p_nodes.device()));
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
    torch::Tensor Element_3D::_shape_function_derivative(const torch::Tensor &p_shape_function, int p_ind)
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
    torch::Tensor Element_3D::_get_interpolation_coordinates(const torch::Tensor &p_nodes) const
    {
        auto pp = torch::zeros({this->m_cls.m_num_gaussian, this->m_cls.m_shape_function[0].size(1)},
                               torch::TensorOptions().device(p_nodes.device()));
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
    torch::Tensor Element_3D::get_gaussian_points(const torch::Tensor &p_nodes) const
    {
        const std::shared_lock lock(this->m_cls.m_mutex);
        const auto pp = this->_get_interpolation_coordinates(this->m_cls.m_gaussian_coordinates);
        const auto shapeFun0 = torch::einsum("ab, gb->ga", {this->m_cls.m_shape_function[0], pp});
        auto gaussian_position = torch::zeros({this->m_cls.m_num_gaussian, this->m_elems.size(0), 3},
                                              torch::TensorOptions().device(p_nodes.device()));
        for (int64_t i = 0; i < this->m_elems.size(1); ++i)
        {
            gaussian_position =
                gaussian_position +
                torch::einsum("g,eI->geI", {shapeFun0.index({Slice(), i}),
                                            p_nodes.index({this->m_elems.index({Slice(), i})})});
        }
        return gaussian_position.to(p_nodes.device());
    }
    torch::Tensor Element_3D::get_deformation_gradient(const torch::Tensor &p_U) const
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

    void Element_3D::init_subclass(ElementClassData &p_cls)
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

    Element_3D::Element_3D(torch::Tensor p_elems_index, torch::Tensor p_elems, ElementClassData &p_cls)
        : Element_3D(p_elems_index, p_elems, p_cls, std::unique_lock(p_cls.m_mutex))
    {
    }

    Element_3D::Element_3D(torch::Tensor p_elems_index, torch::Tensor p_elems, ElementClassData &p_cls,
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

    void Element_3D::initialize(const torch::Tensor &p_nodes)
    {
        this->BaseElement::initialize(p_nodes);
        this->_pre_load_gaussian(p_nodes);
        const auto index0_ =
            torch::stack({this->m_elems.cpu()
                              .t()
                              .reshape({this->m_cls.m_num_nodes_per_elem, 1, 1, 1, -1})
                              .repeat({1, 3, this->m_cls.m_num_nodes_per_elem, 3, 1}),
                          torch::arange(3, torch::kCPU)
                              .reshape({1, 3, 1, 1, 1})
                              .repeat({this->m_cls.m_num_nodes_per_elem, 1, this->m_cls.m_num_nodes_per_elem,
                                       3, this->m_elems.size(0)}),
                          this->m_elems.cpu()
                              .t()
                              .reshape({1, 1, this->m_cls.m_num_nodes_per_elem, 1, -1})
                              .repeat({this->m_cls.m_num_nodes_per_elem, 3, 1, 3, 1}),
                          torch::arange(3, torch::kCPU)
                              .reshape({1, 1, 1, 3, 1})
                              .repeat({this->m_cls.m_num_nodes_per_elem, 3, this->m_cls.m_num_nodes_per_elem,
                                       1, this->m_elems.size(0)})},
                         0)
                .reshape({4, -1});
        auto index0 = torch::zeros({2, index0_.size(1)}, torch::kLong);
        index0[0] = index0_[0] * 3 + index0_[1];
        index0[1] = index0_[2] * 3 + index0_[3];
        const auto scaler = index0.max() + 1;
        const auto index1 = index0[0] * scaler + index0[1];
        const auto index_sorted_matrix = index1.argsort();
        const auto index2 = index1.index({index_sorted_matrix});
        torch::Tensor index_unique;
        std::tie(index_unique, this->m_index_matrix_coalesce, std::ignore) =
            torch::unique_consecutive(index2, true);
        auto inverse_index = torch::zeros_like(index_sorted_matrix, torch::kLong);
        inverse_index.index_put_(
            {index_sorted_matrix},
            torch::arange(0, index_sorted_matrix.max().item<int64_t>() + 1, torch::kLong));
        this->m_index_matrix_coalesce =
            this->m_index_matrix_coalesce.index({inverse_index}).to(p_nodes.device());
        this->m_indices_matrix = torch::zeros({2, index_unique.size(0)}, torch::kLong);
        this->m_indices_matrix[1] = index_unique % scaler;
        this->m_indices_matrix[0] = torch::floor_divide(index_unique, scaler);
        this->m_indices_matrix = this->m_indices_matrix.to(p_nodes.device());
        this->m_indices_force = this->m_elems.cpu()
                                    .index({Slice(), Slice(0, this->m_cls.m_num_nodes_per_elem)})
                                    .transpose(0, 1)
                                    .unsqueeze(1)
                                    .repeat({1, 3, 1});
        this->m_indices_force *= 3;
        this->m_indices_force.index({Slice(), 1, Slice()}) += 1;
        this->m_indices_force.index({Slice(), 2, Slice()}) += 2;
        this->m_indices_force = this->m_indices_force.flatten().to(p_nodes.device());
    }

    torch::Tensor Element_3D::get_potential_energy_density(const torch::Tensor &p_U) const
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

    torch::Tensor Element_3D::potential_Energy(const torch::Tensor &p_RGC,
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

    std::vector<torch::Tensor> Element_3D::_get_EpdUe_EpdUe2(const torch::Tensor &p_U,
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

    std::vector<torch::Tensor> Element_3D::structural_Force(const torch::Tensor &p_RGC,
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

    std::pair<torch::Tensor, torch::Tensor> Element_3D::components_Solid(const torch::Tensor &p_U) const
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

    torch::Tensor Element_3D::get_volumn(const torch::Tensor &p_U) const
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

    torch::Tensor Element_3D::set_required_DoFs(torch::Tensor p_RGC_remain_index) const
    {
        p_RGC_remain_index.index_put_({std::get<0>(torch::_unique(this->m_elems)).cpu()}, true);
        return p_RGC_remain_index;
    }

    namespace
    {
        /// Builds the sorted node tuple used to count coincident faces.
        std::vector<int64_t> sorted_face_nodes(const torch::Tensor &p_face)
        {
            const auto face = p_face.to(torch::kCPU, torch::kLong).contiguous();
            const auto *nodes = static_cast<const int64_t *>(face.const_data_ptr());
            std::vector<int64_t> result(nodes, nodes + face.numel());
            std::sort(result.begin(), result.end());
            return result;
        }
    } // namespace

    std::vector<std::pair<torch::Tensor, int64_t>> Element_3D::extract_boundary_surface_set() const
    {
        const auto &face_defs = this->m_cls.m_surfaceid_map;
        const auto num_surfaces = this->m_cls.m_num_surfaces;
        std::map<std::vector<int64_t>, int64_t> surface_counter;
        for (int64_t sfidx = 0; sfidx < num_surfaces; ++sfidx)
        {
            const auto face_nodes =
                this->m_elems.index({Slice(), torch::tensor(face_defs.at(sfidx), torch::kLong)});
            for (const auto &face : face_nodes.unbind())
            {
                const auto sorted_face = sorted_face_nodes(face);
                surface_counter[sorted_face] += 1;
            }
        }
        std::vector<std::pair<torch::Tensor, int64_t>> surface_sets;
        for (int64_t sfidx = 0; sfidx < num_surfaces; ++sfidx)
        {
            const auto face_nodes =
                this->m_elems.index({Slice(), torch::tensor(face_defs.at(sfidx), torch::kLong)});
            std::vector<int64_t> surf_now;
            for (int64_t elemidx = 0; elemidx < face_nodes.size(0); ++elemidx)
            {
                const auto face = face_nodes[elemidx];
                const auto sorted_face = sorted_face_nodes(face);
                if (surface_counter.at(sorted_face) == 1)
                {
                    surf_now.push_back(elemidx);
                }
            }
            if (!surf_now.empty())
            {
                surface_sets.emplace_back(torch::tensor(surf_now, torch::kLong), sfidx);
            }
        }
        return surface_sets;
    }
    SurfaceList Element_3D::extract_surface(const int64_t p_surface_ind,
                                            const torch::Tensor &p_elems_ind) const
    {
        const auto index_now =
            torch::nonzero(torch::isin(this->m_elems_index.cpu(), p_elems_ind.cpu())).select(1, 0);
        if (index_now.size(0) == 0)
        {
            return {};
        }
        if (p_surface_ind >= 0 && p_surface_ind < this->m_cls.m_num_surfaces)
        {
            const auto face_elems =
                this->m_elems.index({index_now})
                    .index({Slice(),
                            torch::tensor(this->m_cls.m_surfaceid_map.at(p_surface_ind), torch::kLong)});
            return {initialize_surfaces(face_elems)};
        }
        else
        {
            throw std::invalid_argument("Surface index " + std::to_string(p_surface_ind) +
                                        " not found in surfaceid_map.");
        }
    }
    void Element_3D::detach_tensor_attributes(detail::TensorGraph &p_graph)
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
