#include "model/elements/dimension3/c3d4.h"
#include "model/elements/dimension3/c3d6.h"
#include "model/elements/dimension3/c3d8.h"
#include "model/elements/dimension3/c3d10.h"
#include "model/elements/dimension3/c3d15.h"
#include "model/elements/dimension3/c3d20.h"
#include "model/elements/materials/linear_elastic.h"

#include <cstdint>
#include <numeric>
#include <vector>

namespace
{
    /// Verifies integration geometry and STL connectivity conversion for one solid type.
    ///
    /// @tparam T Concrete solid element type.
    /// @param[in] p_corners Corner-node reference coordinates [corner,3].
    /// @param[in] p_edges Corner pairs defining optional midside nodes.
    /// @param[in] p_volume Analytical reference volume.
    template <class T>
    void check(const torch::Tensor &p_corners, const std::vector<std::pair<int, int>> &p_edges,
               const double p_volume)
    {
        std::vector<torch::Tensor> nodes{p_corners};
        for (const auto &[a, b] : p_edges)
        {
            nodes.push_back(((p_corners[a] + p_corners[b]) * .5).unsqueeze(0));
        }
        const auto X = torch::cat(nodes);
        const auto mat = std::make_shared<torchfea::LinearElastic>(
            torchfea::LinearElasticDefinition{},
            torchfea::LinearElasticParameters(torch::tensor(10.), torch::tensor(.25)));
        std::vector<int64_t> connectivity(static_cast<std::size_t>(X.size(0)));
        std::iota(connectivity.begin(), connectivity.end(), int64_t{0});
        T element(torchfea::ElementDefinition({connectivity}, mat));
        element.update(X, 0);
        TORCH_CHECK(std::abs(element.get_weights().sum().template item<double>() - p_volume) < 1e-6);
        const auto id = torch::einsum("ai,eqaj->eqij", {X, element.get_gradients()});
        TORCH_CHECK(torch::allclose(id, torch::eye(3, X.options()).expand_as(id), 1e-8, 1e-9));
        TORCH_CHECK(element.get_gradients().sum(2).abs().max().template item<double>() < 1e-8);
        auto jacobian = element.get_jacobian();
        jacobian.zero_();
        TORCH_CHECK(torch::linalg_det(element.get_jacobian()).gt(0.).all().template item<bool>());

        auto second_connectivity = connectivity;
        for (auto &node : second_connectivity)
        {
            node += X.size(0);
        }
        T batched(torchfea::ElementDefinition({connectivity, second_connectivity}, mat));
        const auto combined_nodes = torch::cat({X, X + 2.});
        batched.update(combined_nodes, 0);
        TORCH_CHECK(std::abs(batched.get_weights().sum().template item<double>() - 2. * p_volume) < 1e-6);
        auto displacement = torch::zeros({combined_nodes.numel()}, X.options());
        displacement.index_put_({X.numel() + 3}, .01);
        const auto force = batched.get_force(displacement);
        TORCH_CHECK(torch::equal(force.m_indices, torch::arange(combined_nodes.numel(), torch::kLong)));
        TORCH_CHECK(force.m_values.slice(0, 0, X.numel()).eq(0.).all().template item<bool>());
        TORCH_CHECK(force.m_values.slice(0, X.numel()).abs().max().template item<double>() > 0.);

        T empty(torchfea::ElementDefinition({}, mat));
        empty.update(X, 0);
        TORCH_CHECK(empty.get_weights().numel() == 0);
        TORCH_CHECK(
            empty.get_potential_energy(torch::zeros({X.numel()}, X.options())).template item<double>() == 0.);

        auto short_connectivity = connectivity;
        short_connectivity.pop_back();
        T invalid(torchfea::ElementDefinition({connectivity, short_connectivity}, mat));
        bool rejected = false;
        try
        {
            invalid.update(combined_nodes, 0);
        }
        catch (const c10::Error &)
        {
            rejected = true;
        }
        TORCH_CHECK(rejected, "Solid connectivity rows must match the element type.");
    }
}  // namespace
/// Verifies all six solid integration rules and independent Jacobian query storage.
///
/// @return Zero after all checks succeed.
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
        hex, {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6}, {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}},
        8.);
}
