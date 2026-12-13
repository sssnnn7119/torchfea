#include "assembly_fixture.h"
#include "part/elements/dimension3/c3d10.h"
#include "part/elements/dimension3/c3d15.h"
#include "part/elements/dimension3/c3d20.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/dimension3/c3d6.h"
#include "part/elements/dimension3/c3d8.h"
#include "part/elements/materials/linear_elastic.h"

#include <torch/csrc/autograd/autograd.h>

#include <array>
#include <cstdint>
#include <numeric>
#include <type_traits>
#include <vector>

namespace
{
    /// Exposes reference-table generation for analytical compile-time checks.
    struct SolidShapeProbe : torchfea::Element3D
    {
        using Element3D::make_shape;
    };

    /// Coefficients of 2+3x-2y+5z+7xy+11yz+13xz+x^2y+xyz+17x^3+19y^3+23z^3.
    constexpr auto polynomial_coefficients = std::to_array<double>(
        {2., 3., -2., 5., 7., 11., 13., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 17., 19., 23.});
    /// Natural points including the origin and negative coordinates.
    constexpr auto polynomial_points =
        std::to_array<double>({0., 0., 0., 1., 1., 1., -1., 0., 1., -1., 2., 0.});
    /// Analytically known values and gradients in point-major order.
    constexpr auto polynomial_shape =
        std::to_array<double>({2., 3., -2., 5., 100., 77., 75., 99., -3., 67., 2., 61., 118., 64., 220., 12.});
    static_assert(SolidShapeProbe::make_shape<1>(polynomial_coefficients, polynomial_points) ==
                  polynomial_shape);

    /// Two tetrahedra sharing a face contribute once per ordered node pair, including with an offset.
    void check_shared_face()
    {
        using namespace torchfea;
        const auto nodes = torch::tensor({{0., 0., 0.}, {1., 0., 0.}, {0., 1., 0.},
                                          {0., 0., 1.}, {0., 0., -1.}}, torch::kDouble);
        const auto material = std::make_shared<LinearElasticDefinition>(
            LinearElasticParameters(torch::tensor(10., torch::kDouble), torch::tensor(.25, torch::kDouble)));
        const C3D4Definition definition({{0, 1, 2, 3}, {0, 2, 1, 4}}, material);
        constexpr int64_t offset = 6;
        AssemblyDefinition model;
        model.add_part(PartDefinition(
            PartParameters(torch::zeros({2, 3}, nodes.options()))), "prefix");
        model.add_part(PartDefinition(
            test::solid_mesh(nodes, std::make_shared<C3D4Definition>(definition))), "part");
        model.add_instance(InstanceDefinition("prefix"), "a");
        model.add_instance(InstanceDefinition("part"), "b");
        const auto assembly = model.create_component();
        assembly->bind_parents();
        assembly->build_runtimes();
        const auto *runtime = &assembly->get_runtime().get_instance("b");
        const auto direction = torch::arange(offset + nodes.numel(), nodes.options()).cos();
        const auto displacement = (direction.sin() * .02).requires_grad_(true);
        const auto response = runtime->get_force_and_tangent(displacement);
        constexpr int64_t entries = (2 * 4 * 4 - 3 * 3) * 9;
        const auto keys = response.m_indices[0] * displacement.numel() + response.m_indices[1];
        TORCH_CHECK(keys.numel() == entries && std::get<0>(torch::_unique(keys)).numel() == entries);
        TORCH_CHECK(response.m_indices.min().item<int64_t>() == offset);
        const auto force = torch::autograd::grad({runtime->get_potential_energy(displacement)},
                                                 {displacement}, {}, true, true).front();
        const auto curvature = torch::autograd::grad({force.dot(direction)}, {displacement}).front();
        const auto action = torch::zeros_like(displacement).index_add(
            0, response.m_indices[0], response.m_values * direction.index_select(0, response.m_indices[1]));
        TORCH_CHECK(torch::allclose(action, curvature, 1e-10, 1e-12));
    }

    /// Verifies integration geometry and STL connectivity conversion for one solid type.
    ///
    /// @tparam T Concrete solid element type.
    /// @tparam D Definition used to build the solid block.
    /// @param[in] p_corners Corner-node reference coordinates [corner,3].
    /// @param[in] p_edges Corner pairs defining optional midside nodes.
    /// @param[in] p_volume Analytical reference volume.
    template <class T, class D>
    void check(const torch::Tensor &p_corners, const std::vector<std::pair<int, int>> &p_edges,
               const double p_volume)
    {
        static_assert(std::is_base_of_v<torchfea::Element3D, T>);
        static_assert(std::is_base_of_v<torchfea::Element3DDefinition, D>);
        static_assert(std::is_base_of_v<torchfea::Element3DParameters, typename T::Parameters>);
        static_assert(std::is_base_of_v<torchfea::Element3DRuntime, typename T::Runtime>);
        std::vector<torch::Tensor> nodes{p_corners};
        for (const auto &[a, b] : p_edges)
        {
            nodes.push_back(((p_corners[a] + p_corners[b]) * .5).unsqueeze(0));
        }
        const auto X = torch::cat(nodes);
        const auto mat = std::make_shared<torchfea::LinearElasticDefinition>(
            torchfea::LinearElasticParameters(torch::tensor(10.), torch::tensor(.25)));
        std::vector<int64_t> connectivity(static_cast<std::size_t>(X.size(0)));
        std::iota(connectivity.begin(), connectivity.end(), int64_t{0});
        const D element_def({connectivity}, mat);
        const auto element_assembly = torchfea::test::mesh_assembly(
            torchfea::test::solid_mesh(X, std::make_shared<D>(element_def)));
        auto *const element = &dynamic_cast<T &>(element_assembly->get_part("part").get_element("block"));
        static_assert(std::is_same_v<decltype(element->get_parameters()), decltype(element_def.m_parameters)>);
        static_assert(std::is_base_of_v<torchfea::EmptyParameters, decltype(element_def.m_parameters)>);
        element->set_parameters(element->get_parameters());
        element_assembly->build_runtimes();
        const torchfea::Element3D &solid = *element;
        const auto snapshot = solid.get_shared_runtime();
        TORCH_CHECK(dynamic_cast<const typename T::Runtime *>(snapshot.get()));
        const auto runtime = element->get_shared_runtime();
        static_assert(std::is_same_v<decltype(element->get_shared_runtime()), std::shared_ptr<const typename T::Runtime>>);
        TORCH_CHECK(snapshot == runtime && runtime.get() == &element->get_runtime());
        TORCH_CHECK(snapshot == element_assembly->get_part("part").get_runtime().m_elements_runtime.at("block"));
        TORCH_CHECK(std::abs(element->get_runtime().get_weights().sum().template item<double>() - p_volume) <
                    1e-6);
        const auto id = torch::einsum("ai,eqaj->eqij", {X, element->get_runtime().get_gradients()});
        TORCH_CHECK(torch::allclose(id, torch::eye(3, X.options()).expand_as(id), 1e-8, 1e-9));
        TORCH_CHECK(element->get_runtime().get_gradients().sum(2).abs().max().template item<double>() < 1e-8);
        const auto hessians = runtime->get_shape_hessians();
        TORCH_CHECK(torch::allclose(hessians, hessians.transpose(-1, -2), 1e-12, 1e-12));
        TORCH_CHECK(hessians.sum(2).abs().max().template item<double>() < 1e-12);
        TORCH_CHECK(torch::einsum("ai,eqajk->eqijk", {X, hessians}).abs().max().template item<double>() < 1e-12);
        TORCH_CHECK((hessians.abs().max().template item<double>() == 0.) == (X.size(0) == 4));
        if constexpr (std::is_same_v<T, torchfea::C3D20>)
        {
            const auto shape = runtime->get_shape_functions();
            TORCH_CHECK(torch::linalg_matrix_rank(shape).template item<int64_t>() == 20);
            const auto points = runtime->get_gaussian_points()[0];
            for (int axis = 0; axis < 3; ++axis)
            {
                // Reproduce x^2*y*z and its cyclic permutations on the reference cube.
                const auto values = X.prod(1) * X.select(1, axis);
                const auto expected = points.prod(1) * points.select(1, axis);
                TORCH_CHECK(torch::allclose(shape.matmul(values), expected, 1.e-12, 1.e-12));
                const auto second = hessians[0].select(2, axis).select(2, axis).matmul(values);
                TORCH_CHECK(torch::allclose(second, 2. * points.select(1, (axis + 1) % 3) *
                                                       points.select(1, (axis + 2) % 3), 1.e-12, 1.e-12));
            }
            const auto response = runtime->get_force_and_tangent(torch::zeros({60}, X.options()));
            const auto stiffness = torch::sparse_coo_tensor(response.m_indices, response.m_values, {60, 60}).to_dense();
            TORCH_CHECK(torch::linalg_matrix_rank(stiffness).template item<int64_t>() == 54);
        }
        auto jacobian = element->get_runtime().get_jacobian();
        jacobian.zero_();
        TORCH_CHECK(
            torch::linalg_det(element->get_runtime().get_jacobian()).gt(0.).all().template item<bool>());

        auto second_connectivity = connectivity;
        for (auto &node : second_connectivity)
        {
            node += X.size(0);
        }
        const D batched_def({connectivity, second_connectivity}, mat);
        const auto combined_nodes = torch::cat({X, X + 2.});
        const auto batched_assembly = torchfea::test::mesh_assembly(
            torchfea::test::solid_mesh(combined_nodes, std::make_shared<D>(batched_def)));
        auto *const batched = &dynamic_cast<T &>(batched_assembly->get_part("part").get_element("block"));
        batched_assembly->build_runtimes();
        TORCH_CHECK(std::abs(batched->get_runtime().get_weights().sum().template item<double>() -
                             2. * p_volume) < 1e-6);
        auto displacement = torch::zeros({combined_nodes.numel()}, X.options());
        displacement.index_put_({X.numel() + 3}, .01);
        const auto force = batched->get_runtime().get_force(displacement);
        TORCH_CHECK(torch::equal(force.m_indices, torch::arange(combined_nodes.numel(), torch::kLong)));
        TORCH_CHECK(force.m_values.slice(0, 0, X.numel()).eq(0.).all().template item<bool>());
        TORCH_CHECK(force.m_values.slice(0, X.numel()).abs().max().template item<double>() > 0.);

        const D empty_def({}, mat);
        const auto empty_assembly = torchfea::test::mesh_assembly(
            torchfea::test::solid_mesh(X, std::make_shared<D>(empty_def)));
        auto *const empty = &dynamic_cast<T &>(empty_assembly->get_part("part").get_element("block"));
        empty_assembly->build_runtimes();
        TORCH_CHECK(empty->get_runtime().get_weights().numel() == 0);
        TORCH_CHECK(empty->get_runtime()
                        .get_potential_energy(torch::zeros({X.numel()}, X.options()))
                        .template item<double>() == 0.);

        auto short_connectivity = connectivity;
        short_connectivity.pop_back();
        const D invalid_def({connectivity, short_connectivity}, mat);
        bool rejected = false;
        try
        {
            const auto invalid = torchfea::test::mesh_assembly(
                torchfea::test::solid_mesh(combined_nodes, std::make_shared<D>(invalid_def)));
            invalid->build_runtimes();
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
    check_shared_face();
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
    check<C3D4, C3D4Definition>(tet, {}, 1. / 6);
    check<C3D6, C3D6Definition>(wedge, {}, 1.);
    check<C3D8, C3D8Definition>(hex, {}, 8.);
    check<C3D10, C3D10Definition>(tet, {{0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 3}, {2, 3}}, 1. / 6);
    check<C3D15, C3D15Definition>(wedge, {{0, 1}, {1, 2}, {2, 0}, {3, 4}, {4, 5}, {5, 3}, {0, 3}, {1, 4}, {2, 5}}, 1.);
    check<C3D20, C3D20Definition>(
        hex, {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6}, {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}},
        8.);
}
