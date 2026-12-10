#include "model/elements/dimension3/c3d4.h"
#include "model/elements/dimension3/c3d6.h"
#include "model/elements/dimension3/c3d8.h"
#include "model/elements/dimension3/c3d10.h"
#include "model/elements/dimension3/c3d15.h"
#include "model/elements/dimension3/c3d20.h"
#include "model/elements/materials/linear_elastic.h"

namespace
{
    template <class T>
    void check(const torch::Tensor &p_corners,
               const std::vector<std::pair<int, int>> &p_edges,
               const double p_volume)
    {
        std::vector<torch::Tensor> nodes{p_corners};
        for (const auto &[a, b] : p_edges)
            nodes.push_back(((p_corners[a] + p_corners[b]) * .5).unsqueeze(0));
        const auto X = torch::cat(nodes);
        const auto mat = std::make_shared<torchfea::LinearElastic>(
            torchfea::LinearElasticDefinition{},
            torchfea::LinearElasticParameters(torch::tensor(10.), torch::tensor(.25)));
        const T element(
            torchfea::ElementDefinition(torch::arange(X.size(0), torch::kLong).unsqueeze(0), mat));
        const auto runtime = element.prepare(X, 0);
        TORCH_CHECK(std::abs(runtime.m_weights.sum().template item<double>() - p_volume) < 1e-6);
        const auto id = torch::einsum("ai,eqaj->eqij", {X, runtime.m_gradients});
        TORCH_CHECK(torch::allclose(id, torch::eye(3, X.options()).expand_as(id), 1e-8, 1e-9));
        TORCH_CHECK(runtime.m_gradients.sum(2).abs().max().template item<double>() < 1e-8);
    }
}  // namespace
int main()
{
    using namespace torchfea;
    const auto tet = torch::tensor({{0., 0., 0.}, {1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}, torch::kDouble);
    const auto wedge =
        torch::tensor({{0., 0., -1.}, {1., 0., -1.}, {0., 1., -1.}, {0., 0., 1.}, {1., 0., 1.}, {0., 1., 1.}},
                      torch::kDouble);
    const auto hex = torch::tensor({{-1., -1., -1.},
                                    {1., -1., -1.},
                                    {1., 1., -1.},
                                    {-1., 1., -1.},
                                    {-1., -1., 1.},
                                    {1., -1., 1.},
                                    {1., 1., 1.},
                                    {-1., 1., 1.}},
                                   torch::kDouble);
    check<C3D4>(tet, {}, 1. / 6);
    check<C3D6>(wedge, {}, 1.);
    check<C3D8>(hex, {}, 8.);
    check<C3D10>(tet, {{0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 3}, {2, 3}}, 1. / 6);
    check<C3D15>(wedge, {{0, 1}, {1, 2}, {2, 0}, {3, 4}, {4, 5}, {5, 3}, {0, 3}, {1, 4}, {2, 5}}, 1.);
    check<C3D20>(
        hex,
        {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6}, {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}},
        8.);
}
