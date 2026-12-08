#include "model/elements/dimension3/surfaces/base_surface.h"

#include "detail/tensor_graph.h"
#include "model/part.h"
#include <stdexcept>
namespace torchfea
{
    using torch::indexing::Slice;
    BaseSurface::BaseSurface(torch::Tensor p_elems) : m_elems(std::move(p_elems))
    {
    }
    void BaseSurface::initialize(const Part &p_part)
    {
        this->m_part = p_part.m_surface_reference;
    }
    torch::Tensor BaseSurface::surf_elems_circ() const
    {
        return this->m_elems;
    }
    torch::Tensor BaseSurface::trimesh() const
    {
        return this->m_elems;
    }
    void BaseSurface::_pre_load_gaussian(const torch::Tensor &p_gauss_coordinates,
                                         const torch::Tensor &p_nodes)
    {
        auto pp = torch::zeros({this->m_num_gaussian, this->m_shape_function[0].size(1)},
                               torch::TensorOptions().device(p_nodes.device()));
        pp.index({Slice(), 0}) = 1;
        pp.index({Slice(), 1}) = p_gauss_coordinates.index({Slice(), 0});
        pp.index({Slice(), 2}) = p_gauss_coordinates.index({Slice(), 1});
        if (this->m_shape_function[0].size(1) > 3)
        {
            pp.index({Slice(), 3}) =
                p_gauss_coordinates.index({Slice(), 0}) * p_gauss_coordinates.index({Slice(), 1});
        }
        if (this->m_shape_function[0].size(1) > 4)
        {
            pp.index({Slice(), 4}) = p_gauss_coordinates.index({Slice(), 0}).pow(2);
            pp.index({Slice(), 5}) = p_gauss_coordinates.index({Slice(), 1}).pow(2);
        }
        if (this->m_shape_function[0].size(1) > 6)
        {
            pp.index({Slice(), 6}) =
                p_gauss_coordinates.index({Slice(), 0}).pow(2) * p_gauss_coordinates.index({Slice(), 1});
            pp.index({Slice(), 7}) =
                p_gauss_coordinates.index({Slice(), 0}) * p_gauss_coordinates.index({Slice(), 1}).pow(2);
        }
        const auto shapeFun0 = torch::einsum("ab, gb->ga", {this->m_shape_function[0], pp});
        const auto shapeFun1 = torch::einsum("mab, gb->gma", {this->m_shape_function[1], pp});
        this->m_shape_function_gaussian = {shapeFun0, shapeFun1};
        auto Jacobian = torch::zeros({this->m_num_gaussian, this->m_elems.size(0), 3, 2},
                                     torch::TensorOptions().device(p_nodes.device()));
        const auto shape_now = this->m_shape_function[1];
        for (int64_t i = 0; i < this->m_num_nodes_per_elem; ++i)
        {
            Jacobian += torch::einsum("gb,mb,ei->geim", {pp, shape_now.index({Slice(), i}),
                                                         p_nodes.index({this->m_elems.index({Slice(), i})})});
        }
        this->m_det_Jacobian = torch::einsum("geim, gein->gemn", {Jacobian, Jacobian}).det().sqrt();
    }
    torch::Tensor BaseSurface::_shape_function_derivative(const torch::Tensor &p_shape_function,
                                                          const int p_ind) const
    {
        auto result = torch::zeros_like(p_shape_function);
        if (p_ind == 0)
        {
            result.index({Slice(), 0}) = p_shape_function.index({Slice(), 1});
            if (p_shape_function.size(1) > 3)
            {
                result.index({Slice(), 2}) = p_shape_function.index({Slice(), 3});
            }
            if (p_shape_function.size(1) > 4)
            {
                result.index({Slice(), 1}) = 2 * p_shape_function.index({Slice(), 4});
            }
            if (p_shape_function.size(1) > 6)
            {
                result.index({Slice(), 3}) = 2 * p_shape_function.index({Slice(), 6});
                result.index({Slice(), 5}) = p_shape_function.index({Slice(), 7});
            }
        }
        else if (p_ind == 1)
        {
            result.index({Slice(), 0}) = p_shape_function.index({Slice(), 2});
            if (p_shape_function.size(1) > 3)
            {
                result.index({Slice(), 1}) = p_shape_function.index({Slice(), 3});
            }
            if (p_shape_function.size(1) > 4)
            {
                result.index({Slice(), 2}) = 2 * p_shape_function.index({Slice(), 5});
            }
            if (p_shape_function.size(1) > 6)
            {
                result.index({Slice(), 4}) = p_shape_function.index({Slice(), 6});
                result.index({Slice(), 3}) = 2 * p_shape_function.index({Slice(), 7});
            }
        }
        return result;
    }
    torch::Tensor BaseSurface::gaussian_points_position(const torch::Tensor &p_nodes) const
    {
        TORCH_CHECK(this->m_part, "Surface must be initialized before evaluating geometry.");
        auto gaussian_points =
            torch::zeros({this->m_num_gaussian, this->m_elems.size(0), 3}, this->m_part->nodes().options());
        for (int64_t a = 0; a < this->m_num_nodes_per_elem; ++a)
        {
            gaussian_points +=
                torch::einsum("g, ei->gei", {this->m_shape_function_gaussian[0].index({Slice(), a}),
                                             p_nodes.index({this->m_elems.index({Slice(), a})})});
        }
        return gaussian_points;
    }
    torch::Tensor BaseSurface::get_gaussian_normal(const torch::Tensor &p_nodes) const
    {
        TORCH_CHECK(this->m_part, "Surface must be initialized before evaluating geometry.");
        auto rdu = torch::zeros({this->m_num_gaussian, this->m_elems.size(0), 3, 2},
                                this->m_part->nodes().options());
        for (int64_t a = 0; a < this->m_num_nodes_per_elem; ++a)
        {
            rdu += torch::einsum("gm, ei->geim",
                                 {this->m_shape_function_gaussian[1].index({Slice(), Slice(), a}),
                                  p_nodes.index({this->m_elems.index({Slice(), a})})});
        }
        const auto gaussian_normals = torch::cross(rdu.index({Slice(), Slice(), Slice(), 0}),
                                                   rdu.index({Slice(), Slice(), Slice(), 1}), -1);
        return gaussian_normals;
    }
    std::array<torch::Tensor, 3> BaseSurface::evaluate_shape_functions(
        const torch::Tensor &p_local_coordinates) const
    {
        if (p_local_coordinates.size(-1) != 2)
        {
            throw std::invalid_argument("Surface local coordinates must have two components.");
        }
        const auto coordinates = p_local_coordinates.unbind(-1);
        const auto &g = coordinates[0];
        const auto &h = coordinates[1];
        auto basis = torch::stack({torch::ones_like(g), g, h, g * h, g * g, h * h, g * g * h, g * h * h}, -1);
        const auto coefficients = this->m_shape_function.at(0).to(p_local_coordinates);
        basis = basis.slice(-1, 0, coefficients.size(-1));
        const auto first = torch::stack([&] {
            std::array<torch::Tensor, 2> derivatives;
            for (int i = 0; i < 2; ++i)
            {
                derivatives[i] = this->_shape_function_derivative(coefficients, i);
            }
            return derivatives;
        }());
        const auto second = torch::stack([&] {
            std::array<torch::Tensor, 2> derivatives;
            for (int i = 0; i < 2; ++i)
            {
                std::array<torch::Tensor, 2> row;
                for (int j = 0; j < 2; ++j)
                {
                    row[j] = this->_shape_function_derivative(first[i], j);
                }
                derivatives[i] = torch::stack(row);
            }
            return derivatives;
        }());
        return {torch::einsum("am,...m->...a", {coefficients, basis}),
                torch::einsum("iam,...m->...ia", {first, basis}),
                torch::einsum("ijam,...m->...ija", {second, basis})};
    }
    void BaseSurface::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        p_graph.detach(this->m_elems);
        p_graph.detach(this->m_shape_function_gaussian);
        p_graph.detach(this->m_shape_function);
        p_graph.detach(this->m_gaussian_weight);
        p_graph.detach(this->m_det_Jacobian);
    }
} // namespace torchfea
