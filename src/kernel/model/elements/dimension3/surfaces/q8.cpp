#include "model/elements/dimension3/surfaces/q8.h"
#include "model/part.h"
namespace torchfea
{
    using torch::indexing::Slice;
    Q8::Q8(torch::Tensor p_elems) : BaseSurface(p_elems)
    {
    }
    void Q8::initialize(const Part &p_part)
    {
        this->BaseSurface::initialize(p_part);
        this->m_shape_function = {torch::tensor({{-0.25, 0.0, 0.0, 0.25, 0.25, 0.25, -0.25, -0.25},
                                                 {-0.25, 0.0, 0.0, -0.25, 0.25, 0.25, -0.25, 0.25},
                                                 {-0.25, 0.0, 0.0, 0.25, 0.25, 0.25, 0.25, 0.25},
                                                 {-0.25, 0.0, 0.0, -0.25, 0.25, 0.25, 0.25, -0.25},
                                                 {0.5, 0.0, -0.5, 0.0, -0.5, 0.0, 0.5, 0.0},
                                                 {0.5, 0.5, 0.0, 0.0, 0.0, -0.5, 0.0, -0.5},
                                                 {0.5, 0.0, 0.5, 0.0, -0.5, 0.0, -0.5, 0.0},
                                                 {0.5, -0.5, 0.0, 0.0, 0.0, -0.5, 0.0, 0.5}},
                                                torch::TensorOptions().device(p_part.m_nodes.device()))};
        auto shape_i = torch::zeros({2, 8, 8}, torch::TensorOptions().device(p_part.m_nodes.device()));
        for (int i = 0; i < 2; ++i)
        {
            shape_i[i] = this->_shape_function_derivative(this->m_shape_function[0], i);
        }
        this->m_shape_function.push_back(shape_i);
        const auto g = torch::sqrt(torch::tensor(3.0 / 5.0));
        const auto pp = torch::tensor({{-g.item<double>(), -g.item<double>()},
                                       {0.0, -g.item<double>()},
                                       {g.item<double>(), -g.item<double>()},
                                       {-g.item<double>(), 0.0},
                                       {0.0, 0.0},
                                       {g.item<double>(), 0.0},
                                       {-g.item<double>(), g.item<double>()},
                                       {0.0, g.item<double>()},
                                       {g.item<double>(), g.item<double>()}},
                                      torch::TensorOptions().device(p_part.m_nodes.device()));
        constexpr double w1 = 5.0 / 9.0;
        constexpr double w2 = 8.0 / 9.0;
        this->m_gaussian_weight =
            torch::tensor({w1 * w1, w2 * w1, w1 * w1, w1 * w2, w2 * w2, w1 * w2, w1 * w1, w2 * w1, w1 * w1},
                          torch::TensorOptions().device(p_part.m_nodes.device()));
        this->m_num_nodes_per_elem = 8;
        this->m_num_gaussian = 9;
        this->_pre_load_gaussian(pp, this->m_part->get_nodes());
    }
    torch::Tensor Q8::surf_elems_circ() const
    {
        return this->m_elems.index({Slice(), torch::tensor({0, 4, 1, 5, 2, 6, 3, 7}, torch::kLong)});
    }
    torch::Tensor Q8::trimesh() const
    {
        return torch::cat({this->m_elems.index({Slice(), torch::tensor({0, 4, 7}, torch::kLong)}),
                           this->m_elems.index({Slice(), torch::tensor({1, 5, 4}, torch::kLong)}),
                           this->m_elems.index({Slice(), torch::tensor({2, 6, 5}, torch::kLong)}),
                           this->m_elems.index({Slice(), torch::tensor({3, 7, 6}, torch::kLong)}),
                           this->m_elems.index({Slice(), torch::tensor({7, 4, 5}, torch::kLong)}),
                           this->m_elems.index({Slice(), torch::tensor({7, 5, 6}, torch::kLong)})},
                          0);
    }
} // namespace torchfea
