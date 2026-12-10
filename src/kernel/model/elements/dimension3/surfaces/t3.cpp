#include "model/elements/dimension3/surfaces/t3.h"
#include "model/part.h"
namespace torchfea
{
    using torch::indexing::Slice;
    T3::T3(torch::Tensor p_elems) : BaseSurface(p_elems)
    {
    }
    void T3::initialize(const Part &p_part)
    {
        this->BaseSurface::initialize(p_part);
        this->m_shape_function = {torch::tensor({{1.0, -1.0, -1.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
                                                torch::TensorOptions().device(p_part.m_nodes.device()))};
        auto shape_i = torch::zeros({2, 3, 3}, torch::TensorOptions().device(p_part.m_nodes.device()));
        for (int i = 0; i < 2; ++i)
        {
            shape_i[i] = this->_shape_function_derivative(this->m_shape_function[0], i);
        }
        this->m_shape_function.push_back(shape_i);
        const auto pp =
            torch::tensor({{1.0 / 3.0, 1.0 / 3.0}}, torch::TensorOptions().device(p_part.m_nodes.device()));
        this->m_gaussian_weight =
            torch::tensor({0.5}, torch::TensorOptions().device(p_part.m_nodes.device()));
        this->m_num_nodes_per_elem = 3;
        this->m_num_gaussian = 1;
        this->_pre_load_gaussian(pp, this->m_part->get_nodes());
    }
} // namespace torchfea
