#include "model/elements/dimension3/surfaces/t6.h"
#include "model/part.h"
namespace torchfea
{
    using torch::indexing::Slice;
    T6::T6(torch::Tensor p_elems) : BaseSurface(p_elems)
    {
    }
    void T6::initialize(const Part &p_part)
    {
        this->BaseSurface::initialize(p_part);
        this->m_shape_function = {torch::tensor({{1.0, -3.0, -3.0, 4.0, 2.0, 2.0},
                                                 {0.0, -1.0, 0.0, 0.0, 2.0, 0.0},
                                                 {0.0, 0.0, -1.0, 0.0, 0.0, 2.0},
                                                 {0.0, 4.0, 0.0, -4.0, -4.0, 0.0},
                                                 {0.0, 0.0, 0.0, 4.0, 0.0, 0.0},
                                                 {0.0, 0.0, 4.0, -4.0, 0.0, -4.0}},
                                                torch::TensorOptions().device(p_part.m_nodes.device()))};
        auto shape_i = torch::zeros({2, 6, 6}, torch::TensorOptions().device(p_part.m_nodes.device()));
        for (int i = 0; i < 2; ++i)
        {
            shape_i[i] = this->_shape_function_derivative(this->m_shape_function[0], i);
        }
        this->m_shape_function.push_back(shape_i);
        const auto pp =
            torch::tensor({{1.0 / 6.0, 1.0 / 6.0}, {2.0 / 3.0, 1.0 / 6.0}, {1.0 / 6.0, 2.0 / 3.0}},
                          torch::TensorOptions().device(p_part.m_nodes.device()));
        this->m_gaussian_weight = torch::tensor({1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0},
                                                torch::TensorOptions().device(p_part.m_nodes.device()));
        this->m_num_nodes_per_elem = 6;
        this->m_num_gaussian = 3;
        this->_pre_load_gaussian(pp, this->m_part->get_nodes());
    }
    torch::Tensor T6::surf_elems_circ() const
    {
        return this->m_elems.index({Slice(), torch::tensor({0, 3, 1, 4, 2, 5}, torch::kLong)});
    }
    torch::Tensor T6::trimesh() const
    {
        const auto tri_elems_1 = this->m_elems.index({Slice(), torch::tensor({0, 3, 5}, torch::kLong)});
        const auto tri_elems_2 = this->m_elems.index({Slice(), torch::tensor({1, 4, 3}, torch::kLong)});
        const auto tri_elems_3 = this->m_elems.index({Slice(), torch::tensor({2, 5, 4}, torch::kLong)});
        const auto tri_elems_4 = this->m_elems.index({Slice(), torch::tensor({3, 4, 5}, torch::kLong)});
        return torch::cat({tri_elems_1, tri_elems_2, tri_elems_3, tri_elems_4}, 0);
    }
} // namespace torchfea
