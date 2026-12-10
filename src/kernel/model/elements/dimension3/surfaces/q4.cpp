#include "model/elements/dimension3/surfaces/q4.h"
#include "model/part.h"
namespace torchfea
{
    using torch::indexing::Slice;
    Q4::Q4(torch::Tensor p_elems) : BaseSurface(p_elems)
    {
    }
    void Q4::initialize(const Part &p_part)
    {
        this->BaseSurface::initialize(p_part);
        this->m_shape_function = {torch::tensor({{0.25, -0.25, -0.25, 0.25},
                                                 {0.25, 0.25, -0.25, -0.25},
                                                 {0.25, 0.25, 0.25, 0.25},
                                                 {0.25, -0.25, 0.25, -0.25}},
                                                torch::TensorOptions().device(p_part.m_nodes.device()))};
        auto shape_i = torch::zeros({2, 4, 4}, torch::TensorOptions().device(p_part.m_nodes.device()));
        for (int i = 0; i < 2; ++i)
        {
            shape_i[i] = this->_shape_function_derivative(this->m_shape_function[0], i);
        }
        this->m_shape_function.push_back(shape_i);
        const auto g = 1.0 / torch::sqrt(torch::tensor(3.0));
        const auto pp = torch::tensor({{-g.item<double>(), -g.item<double>()},
                                       {g.item<double>(), -g.item<double>()},
                                       {g.item<double>(), g.item<double>()},
                                       {-g.item<double>(), g.item<double>()}},
                                      torch::TensorOptions().device(p_part.m_nodes.device()));
        this->m_gaussian_weight =
            torch::tensor({1.0, 1.0, 1.0, 1.0}, torch::TensorOptions().device(p_part.m_nodes.device()));
        this->m_num_nodes_per_elem = 4;
        this->m_num_gaussian = 4;
        this->_pre_load_gaussian(pp, this->m_part->get_nodes());
    }
    torch::Tensor Q4::trimesh() const
    {
        return torch::cat({this->m_elems.index({Slice(), torch::tensor({0, 1, 2}, torch::kLong)}),
                           this->m_elems.index({Slice(), torch::tensor({0, 2, 3}, torch::kLong)})},
                          0);
    }
} // namespace torchfea
