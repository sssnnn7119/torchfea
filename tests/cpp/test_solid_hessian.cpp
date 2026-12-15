#include "assembly_fixture.h"
#include "part/elements/dimension3/c3d8.h"
#include "part/elements/dimension3/c3d10.h"
#include "part/elements/dimension3/c3d20.h"
#include "part/elements/materials/linear_elastic.h"

#include <torch/csrc/autograd/autograd.h>

#include <numbers>
#include <numeric>

namespace
{
    using namespace torchfea;

    // Evaluate independent closed-form shapes after locally inverting the physical map.
    template <class D, class Shape>
    void check(const torch::Tensor &p_nodes, const torch::Tensor &p_point, const Shape &p_shape)
    {
        std::vector<int64_t> row(p_nodes.size(0));
        std::iota(row.begin(), row.end(), 0);
        D block({row});
        block.add_material(LinearElasticDefinition(LinearElasticParameters(torch::tensor(1.), torch::tensor(.25))));
        const auto nodes = p_nodes.clone().requires_grad_(true);
        PartDefinition part{PartParameters(nodes)};
        part.add_element(std::move(block), "block");
        const auto assembly = test::mesh_assembly(part);
        auto &mesh = assembly->get_part("part");
        const auto &solid = dynamic_cast<const Element3D &>(mesh.get_element("block"));
        assembly->prepare();
        const auto H = solid.get_shape_hessians()[0][0];
        TORCH_CHECK(torch::einsum("ai,ajk->ijk", {nodes, H}).abs().max().item<double>() < 1e-12);
        const auto derivative = torch::autograd::grad({H.square().sum()}, {nodes}).front();

        const auto origin = p_shape(p_point).matmul(p_nodes);
        const auto inverse = torch::linalg_inv(solid.get_jacobian()[0][0].detach());
        const auto shape = [&](const torch::Tensor &p_delta)
        {
            auto xi = p_point;
            for (int i = 0; i < 5; ++i)
            {
                xi = xi + inverse.matmul(origin + p_delta - p_shape(xi).matmul(p_nodes));
            }
            return p_shape(xi);
        };
        constexpr double h = 5.e-5;
        const auto directions = torch::eye(3, nodes.options()) * h;
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                const auto a = directions[i], b = directions[j];
                const auto diff = (shape(a + b) - shape(a - b) - shape(b - a) + shape(-a - b)) / (4 * h * h);
                TORCH_CHECK(torch::allclose(diff, H.select(1, i).select(1, j), 1.e-6, 3.e-7));
            }
        }
        const auto direction = torch::arange(nodes.numel(), nodes.options()).reshape_as(nodes).sin();
        const auto evaluate = [&](const double p_step)
        {
            part.m_parameters = PartParameters(p_nodes + p_step * direction);
            const auto perturbed = part.create_component();
            perturbed->prepare();
            const auto &block = dynamic_cast<const Element3D &>(perturbed->get_element("block"));
            return block.get_shape_hessians()[0][0].square().sum();
        };
        constexpr double eps = 1.e-6;
        const auto plus = evaluate(eps);
        const auto minus = evaluate(-eps);
        TORCH_CHECK(torch::allclose((plus - minus) / (2 * eps), (derivative * direction).sum(), 1.e-7, 1.e-8));
    }
}

int main()
{
    const auto signs = torch::tensor({{-1., -1., -1.},
                                      {1., -1., -1.},
                                      {1., 1., -1.},
                                      {-1., 1., -1.},
                                      {-1., -1., 1.},
                                      {1., -1., 1.},
                                      {1., 1., 1.},
                                      {-1., 1., 1.}},
                                     torch::kDouble);
    const auto hex = signs.clone();
    hex[0][2] = -.6;
    hex[2][0] = 1.2;
    check<torchfea::C3D8Definition>(hex, torch::full({3}, -1. / std::numbers::sqrt3, signs.options()),
                                    [&](const auto &p_x) { return (1. + p_x * signs).prod(1) / 8.; });

    // Check a curved edge using the closed-form serendipity functions independently
    // of the polynomial table used to generate values and both derivative orders.
    const auto mids = torch::tensor({{0., -1., -1.},
                                     {1., 0., -1.},
                                     {0., 1., -1.},
                                     {-1., 0., -1.},
                                     {0., -1., 1.},
                                     {1., 0., 1.},
                                     {0., 1., 1.},
                                     {-1., 0., 1.},
                                     {-1., -1., 0.},
                                     {1., -1., 0.},
                                     {1., 1., 0.},
                                     {-1., 1., 0.}},
                                    torch::kDouble);
    const auto curved = torch::cat({signs, mids});
    curved[8][2] = -1.1;
    curved[17][0] = 1.05;
    check<torchfea::C3D20Definition>(curved, torch::full({3}, -std::sqrt(.6), signs.options()),
                                     [&](const auto &p_x)
                                     {
                                         const auto corner =
                                             (1. + signs * p_x).prod(1) * ((signs * p_x).sum(1) - 2.) / 8.;
                                         const auto edge =
                                             torch::where(mids.eq(0.), 1. - p_x.square(), 1. + mids * p_x).prod(1) / 4.;
                                         return torch::cat({corner, edge});
                                     });

    const auto tet = torch::tensor({{0., 0., 0.},
                                    {1., 0., 0.},
                                    {0., 1., 0.},
                                    {0., 0., 1.},
                                    {.5, .04, 0.},
                                    {.5, .5, 0.},
                                    {0., .5, 0.},
                                    {.03, 0., .5},
                                    {.5, 0., .5},
                                    {0., .5, .5}},
                                   torch::kDouble);
    check<torchfea::C3D10Definition>(
        tet, torch::full({3}, .1381966, signs.options()),
        [](const auto &p_x)
        {
            const auto L = torch::cat({(1. - p_x.sum()).reshape({1}), p_x});
            return torch::cat({L * (2. * L - 1.), 4. * torch::stack({L[0] * L[1], L[1] * L[2], L[2] * L[0], L[0] * L[3],
                                                                     L[1] * L[3], L[2] * L[3]})});
        });
}
