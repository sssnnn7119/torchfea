#include "assembly/loads/pressure.h"
#include "assembly_fixture.h"
#include "controller.h"
#include "part/elements/dimension3/c3d10.h"
#include "part/elements/dimension3/c3d15.h"
#include "part/elements/dimension3/c3d20.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/dimension3/c3d6.h"
#include "part/elements/dimension3/c3d8.h"
#include "part/elements/materials/linear_elastic.h"
#include "part/surface/q4.h"
#include "part/surface/q8.h"
#include "part/surface/surfaces.h"
#include "part/surface/t3.h"
#include "part/surface/t6.h"
#include "serialization/archive.h"

#include <torch/csrc/autograd/autograd.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
    /// Exposes reference-table generation for analytical compile-time checks.
    struct SurfaceShapeProbe : torchfea::BaseSurface
    {
        using BaseSurface::make_shape;
    };

    /// Coefficients of 2+3g-5h+7gh+11g^2+13h^2+17g^2h+19gh^2.
    constexpr auto polynomial_coefficients = std::to_array<double>({2., 3., -5., 7., 11., 13., 17., 19.});
    /// Natural points including the origin and negative coordinates.
    constexpr auto polynomial_points = std::to_array<double>({0., 0., 1., 1., -1., 2.});
    /// Analytically known shape values and g/h derivatives in point-major order.
    constexpr auto polynomial_shape = std::to_array<double>({2., 3., -5., 67., 85., 83., -4., 3., -19.});
    static_assert(SurfaceShapeProbe::make_shape<1>(polynomial_coefficients, polynomial_points) == polynomial_shape);

    /// Checks registration order across face types and input order within a group.
    void check_surface_registration()
    {
        using namespace torchfea;
        TORCH_CHECK(!BaseSurfaceDefinition::register_type<T3Definition>(0));
        TORCH_CHECK(!BaseSurfaceDefinition::register_type<Q8Definition>(4));
        const auto groups = create_surface_definitions(
            {{0, 1, 2, 3}, {2, 1, 0}, {0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3, 4, 5}, {0, 1, 2}});
        constexpr std::array<std::string_view, 4> names{"T3", "T6", "Q4", "Q8"};
        TORCH_CHECK(groups.size() == names.size());
        for (std::size_t index = 0; index < names.size(); ++index)
        {
            TORCH_CHECK(groups[index]->get_type() == names[index]);
        }
        const std::vector<std::vector<int64_t>> triangles{{2, 1, 0}, {0, 1, 2}};
        TORCH_CHECK(groups.front()->m_elems == triangles);

        archive::Writer output;
        output.text("UnknownFace");
        archive::Reader input(output.m_data);
        TORCH_CHECK(BaseSurfaceDefinition::deserialize(input) == nullptr);
        input.finish();
    }

    /// Verifies surface references and pressure integration against the original solid-face ordering.
    ///
    /// @tparam D Concrete solid block definition.
    /// @param[in] p_corners Reference corner coordinates [corner,3].
    /// @param[in] p_edges Corner pairs defining midside nodes in the original order.
    /// @param[in] p_faces Original local face-node rows copied from the pre-refactor implementation.
    /// @param[in] p_volume Geometric volume of one reference solid.
    /// @param[in] p_energy Deformed pressure energy evaluated independently with the original determinant
    /// rule.
    template <class D>
    void check(const torch::Tensor &p_corners, const std::vector<std::pair<int, int>> &p_edges,
               const std::vector<std::vector<int64_t>> &p_faces, const double p_volume, const double p_energy)
    {
        using namespace torchfea;
        std::vector<torch::Tensor> node_groups{p_corners};
        for (const auto &[first, second] : p_edges)
        {
            node_groups.push_back(((p_corners[first] + p_corners[second]) * .5).unsqueeze(0));
        }
        const auto reference = torch::cat(node_groups);
        const auto node_count = reference.size(0);
        const auto coordinates = torch::cat({reference + 2., reference + 6.}).requires_grad_(true);
        std::vector<int64_t> first_connectivity(static_cast<std::size_t>(node_count));
        std::iota(first_connectivity.begin(), first_connectivity.end(), int64_t{0});
        auto second_connectivity = first_connectivity;
        for (auto &node : second_connectivity)
        {
            node += node_count;
        }
        const auto material =
            std::make_shared<LinearElasticDefinition>(LinearElasticParameters(torch::tensor(10.), torch::tensor(.25)));
        PartDefinition definition{PartParameters(coordinates)};
        definition.add_element(D(std::vector<std::vector<int64_t>>{first_connectivity}, material), "z_selected");
        definition.add_element(D(std::vector<std::vector<int64_t>>{second_connectivity}, material), "a_other");
        SurfaceDefinition closed;
        for (int64_t face = 0; face < static_cast<int64_t>(p_faces.size()); ++face)
        {
            closed.m_groups.push_back({"z_selected", {0}, face});
            definition.add_surface(SurfaceDefinition({{"z_selected", {0}, face}}), std::to_string(face));
        }
        definition.add_surface(std::move(closed), "closed");
        definition.add_surface(SurfaceDefinition({{"a_other", {0}, 0}, {"z_selected", {0}, 0}}), "both");
        const auto selection_part = definition.create_component();
        TORCH_CHECK(selection_part);
        const auto triangles = selection_part->get_surface("part_extern").get_triangle_mesh();
        int64_t count_triangles = 0;
        for (const auto &face : p_faces)
        {
            count_triangles += 2 * (static_cast<int64_t>(face.size()) - 2);
        }
        TORCH_CHECK(triangles.size(0) == count_triangles && triangles.size(1) == 3);
        const auto vertices = coordinates.index_select(0, triangles.flatten()).view({-1, 3, 3});
        const auto volume = torch::linalg_det(vertices).sum().template item<double>() / 6.;
        TORCH_CHECK(std::abs(volume - 2. * p_volume) < 1e-10);
        for (std::size_t face = 0; face < p_faces.size(); ++face)
        {
            auto extracted = selection_part->get_surface_connectivity(std::to_string(face));
            TORCH_CHECK(extracted == std::vector<std::vector<int64_t>>{p_faces[face]});
            extracted[0][0] = -1;
            TORCH_CHECK(selection_part->get_surface_connectivity(std::to_string(face))[0] == p_faces[face]);
        }
        auto shifted_face = p_faces[0];
        for (auto &node : shifted_face)
        {
            node += node_count;
        }
        const std::vector<std::vector<int64_t>> expected_both{shifted_face, p_faces[0]};
        TORCH_CHECK(selection_part->get_surface_connectivity("both") == expected_both);
        for (const auto &[label, face] :
             std::array<std::pair<int64_t, int64_t>, 2>{{{999, 0}, {0, static_cast<int64_t>(p_faces.size())}}})
        {
            auto invalid = std::make_shared<PartDefinition>(definition);
            invalid->add_surface(SurfaceDefinition({{"z_selected", {label}, face}}), "invalid");
            bool rejected = false;
            try
            {
                invalid->create_component();
            }
            catch (const c10::Error &)
            {
                rejected = true;
            }
            TORCH_CHECK(rejected);
        }

        AssemblyDefinition assembly;
        assembly.add_part(torchfea::PartDefinition(definition), "part");
        assembly.add_instance(torchfea::InstanceDefinition("part", InstanceParameters()), "ins");
        assembly.add_load(PressureDefinition("ins", "closed"), "pressure");
        FEAController controller(std::move(assembly));
        auto *const part = &controller.initialize().get_part("part");
        const auto magnitude = torch::tensor(.7, torch::kDouble).requires_grad_(true);
        auto *const pressure = &dynamic_cast<Pressure &>(controller.get_assembly().get_load("pressure"));
        controller.get_assembly().prepare();
        controller.get_assembly().apply(nullptr,
                                        {"step", {{"pressure", std::make_shared<PressureParameters>(magnitude)}}}, 1.);
        TORCH_CHECK(torch::equal(triangles, part->get_surface("part_extern").get_triangle_mesh()));
        for (const auto &surface : pressure->get_surfaces())
        {
            const auto count = surface->m_shape.size(2);
            const auto &group = surface->get_definition();
            archive::Writer output;
            group.serialize(output);
            TORCH_CHECK(archive::Reader(output.m_data).text() == group.get_type());
            archive::Reader input(output.m_data);
            const auto restored = BaseSurfaceDefinition::deserialize(input);
            input.finish();
            TORCH_CHECK(restored && restored->get_type() == group.get_type() && restored->m_elems == group.m_elems);
            const auto source = restored->create_component();
            TORCH_CHECK(source);
            TORCH_CHECK(
                (count == 3 && dynamic_cast<const T3 *>(source.get()) && dynamic_cast<const T3 *>(surface.get())) ||
                (count == 6 && dynamic_cast<const T6 *>(source.get()) && dynamic_cast<const T6 *>(surface.get())) ||
                (count == 4 && dynamic_cast<const Q4 *>(source.get()) && dynamic_cast<const Q4 *>(surface.get())) ||
                (count == 8 && dynamic_cast<const Q8 *>(source.get()) && dynamic_cast<const Q8 *>(surface.get())));
        }
        const auto zero = torch::zeros({coordinates.numel()}, coordinates.options());
        TORCH_CHECK(std::abs(pressure->get_potential_energy(zero).template item<double>() + .7 * p_volume) < 1e-10);

        const auto direction = torch::cos(torch::arange(coordinates.numel(), zero.options()));
        const auto displacement = (direction.sin() * .03).requires_grad_(true);
        const auto energy = pressure->get_potential_energy(displacement);
        TORCH_CHECK(std::abs(energy.template item<double>() - p_energy) < 1e-10);
        const auto gradient = torch::autograd::grad({energy}, {displacement}, {}, true, true)[0];
        const auto result = pressure->get_force_and_tangent(displacement);
        // Shared nodes and edges must also be merged across triangular and quadrilateral face groups.
        TORCH_CHECK(result.m_force.m_indices.numel() == 3 * node_count);
        TORCH_CHECK(torch::equal(result.m_force.m_indices, torch::arange(3 * node_count, torch::kLong)));
        const auto keys = result.m_indices[0] * displacement.numel() + result.m_indices[1];
        TORCH_CHECK(keys.numel() == std::get<0>(torch::_unique(keys)).numel());
        const auto tangent_gradient =
            torch::autograd::grad({result.m_values.square().sum()}, {magnitude}, {}, true).front();
        TORCH_CHECK(torch::allclose(tangent_gradient, 2. * result.m_values.square().sum() / magnitude));
        const auto force = torch::zeros_like(zero).index_add(0, result.m_force.m_indices, result.m_force.m_values);
        TORCH_CHECK(torch::allclose(force, gradient, 1e-10, 1e-10));
        const auto force_only = pressure->get_force(displacement);
        TORCH_CHECK(torch::allclose(
            force, torch::zeros_like(zero).index_add(0, force_only.m_indices, force_only.m_values), 1e-12, 1e-12));
        const auto tangent = torch::zeros_like(zero).index_add(
            0, result.m_indices[0], result.m_values * direction.index_select(0, result.m_indices[1]));
        const auto curvature = torch::autograd::grad({(gradient * direction).sum()}, {displacement}, {}, true)[0];
        TORCH_CHECK(torch::allclose(tangent, curvature, 1e-10, 1e-10));
        const auto geometry_gradient = torch::autograd::grad({energy}, {coordinates}, {}, true)[0].flatten();
        TORCH_CHECK(torch::allclose(force, geometry_gradient, 1e-10, 1e-10));
        const auto pressure_gradient = torch::autograd::grad({energy}, {magnitude})[0];
        TORCH_CHECK(torch::allclose(pressure_gradient, energy / magnitude, 1e-10, 1e-10));

        const auto plus = pressure->get_force(displacement.detach() + 1e-5 * direction);
        const auto minus = pressure->get_force(displacement.detach() - 1e-5 * direction);
        const auto difference =
            torch::zeros_like(zero).index_add(0, plus.m_indices, (plus.m_values - minus.m_values) / 2e-5);
        TORCH_CHECK(torch::allclose(tangent, difference, 1e-8, 1e-9));
    }

    /// Verifies shared part surfaces with independent instance placement, indices and update snapshots.
    void check_part_surface_sharing()
    {
        using namespace torchfea;
        const auto nodes =
            torch::cat({torch::zeros({1, 3}, torch::kDouble), torch::eye(3, torch::kDouble)}).requires_grad_(true);
        const auto material =
            std::make_shared<LinearElasticDefinition>(LinearElasticParameters(torch::tensor(10.), torch::tensor(.25)));
        PartDefinition definition{PartParameters(nodes)};
        definition.add_element(C3D4Definition(std::vector<std::vector<int64_t>>{{0, 1, 2, 3}}, material), "tet");
        definition.add_surface(SurfaceDefinition({{"tet", {0}, 0}, {"tet", {0}, 1}, {"tet", {0}, 2}, {"tet", {0}, 3}}),
                               "closed");

        const auto rotation = torch::tensor({.1, -.2, .3}, torch::kDouble).requires_grad_(true);
        const auto translation = torch::tensor({1., -.2, .5}, torch::kDouble).requires_grad_(true);
        AssemblyDefinition assembly;
        assembly.add_part(torchfea::PartDefinition(definition), "part");
        assembly.add_instance(torchfea::InstanceDefinition("part", InstanceParameters()), "first");
        assembly.add_instance(torchfea::InstanceDefinition("part", InstanceParameters(translation, rotation)),
                              "second");
        assembly.add_load(PressureDefinition("first", "closed"), "p1");
        assembly.add_load(PressureDefinition("second", "closed"), "p2");
        FEAController controller(std::move(assembly));
        auto *const part = &controller.initialize().get_part("part");
        auto &instance = controller.get_assembly().get_instance("second");
        const auto &identity = controller.get_assembly().get_instance("first");
        TORCH_CHECK(torch::equal(identity.get_rotation_matrix(), torch::eye(3, torch::kDouble)));
        TORCH_CHECK(torch::equal(identity.get_translation(), torch::zeros({3}, torch::kDouble)));
        const auto initial_rotation = instance.get_rotation_matrix();
        auto initial_translation = instance.get_translation();
        TORCH_CHECK(initial_rotation.requires_grad() && initial_translation.requires_grad());
        TORCH_CHECK(torch::allclose(instance.get_nodes(), nodes.matmul(initial_rotation.t()) + initial_translation));
        initial_translation.zero_();
        TORCH_CHECK(torch::equal(instance.get_translation(), translation));
        const auto selection = torch::tensor({3, 0, 3}, torch::kLong);
        const auto selected = instance.get_nodes().index_select(0, selection);
        TORCH_CHECK(torch::allclose(instance.get_nodes(selection), selected));
        TORCH_CHECK(torch::equal(instance.get_node_rgc_indices(selection),
                                 torch::tensor({21, 22, 23, 12, 13, 14, 21, 22, 23}, torch::kLong)));
        auto *const first = &dynamic_cast<Pressure &>(controller.get_assembly().get_load("p1"));
        auto *const second = &dynamic_cast<Pressure &>(controller.get_assembly().get_load("p2"));
        const auto bound = part->get_surfaces("closed").front();
        TORCH_CHECK(first->get_surfaces().front() == bound && second->get_surfaces().front() == bound);
        TORCH_CHECK(!controller.get_assembly().is_prepared());
        const auto target = std::make_shared<PressureParameters>(torch::tensor(.7, torch::kDouble));
        const torchfea::WorkCondition condition{"step", {{"p1", target}, {"p2", target}}};
        controller.get_assembly().prepare();
        auto &local_model = controller.get_assembly();
        TORCH_CHECK(torch::equal(instance.get_rotation_matrix(), initial_rotation));
        TORCH_CHECK(torch::equal(instance.get_translation(), translation));
        TORCH_CHECK(torch::allclose(instance.get_nodes(selection), selected));
        local_model.apply(nullptr, condition, 1.);
        const auto shared = part->get_surfaces("closed");
        TORCH_CHECK(shared.size() == 1 && shared.front()->m_shape.size(2) == 3);
        TORCH_CHECK(first->get_surfaces().front() == shared.front());
        TORCH_CHECK(second->get_surfaces().front() == shared.front());

        const auto &cache = *shared.front();
        TORCH_CHECK(cache.m_connectivity.size(0) == 4);
        TORCH_CHECK(torch::allclose(cache.m_det_jacobian.square(), cache.m_normals.square().sum(2), 1e-12, 1e-12));
        TORCH_CHECK(cache.m_indices.max().item<int64_t>() < 12);
        PartDefinition independent_definition{PartParameters(nodes)};
        independent_definition.add_element(C3D4Definition(std::vector<std::vector<int64_t>>{{0, 1, 2, 3}}, material),
                                           "tet");
        independent_definition.add_surface(*part->get_definition().get_surfaces().at("closed"), "closed");
        const auto independent_assembly = test::mesh_assembly(std::move(independent_definition));
        independent_assembly->prepare();
        const auto *independent = &independent_assembly->get_part("part");
        TORCH_CHECK(independent->get_surfaces("closed").front() != shared.front());

        const auto zero = local_model.get_initial_gc();
        TORCH_CHECK(zero.numel() == 24);
        TORCH_CHECK(std::abs(first->get_potential_energy(zero).item<double>() + .7 / 6.) < 1e-12);
        TORCH_CHECK(
            torch::allclose(first->get_potential_energy(zero), second->get_potential_energy(zero), 1e-12, 1e-12));
        const auto first_force = first->get_force(zero);
        const auto second_force = second->get_force(zero);
        const auto first_system = first->get_force_and_tangent(zero);
        const auto second_system = second->get_force_and_tangent(zero);
        TORCH_CHECK(first_system.m_indices.size(1) == 4 * 4 * 9);
        TORCH_CHECK(torch::equal(first_system.m_indices + 12, second_system.m_indices));
        TORCH_CHECK(first_force.m_indices.max().item<int64_t>() < 12);
        TORCH_CHECK(second_force.m_indices.min().item<int64_t>() >= 12);
        const auto local_force =
            torch::zeros({12}, zero.options()).index_add(0, first_force.m_indices, first_force.m_values);
        const auto rotated_force =
            torch::zeros({12}, zero.options()).index_add(0, second_force.m_indices - 12, second_force.m_values);
        const auto matrix = local_model.get_instance("second").get_rotation_matrix();
        TORCH_CHECK(torch::allclose(rotated_force.reshape({4, 3}), local_force.reshape({4, 3}).matmul(matrix.t()),
                                    1e-10, 1e-10));

        const auto displacement = (torch::arange(24, zero.options()).sin() * .02).requires_grad_(true);
        const auto energy = second->get_potential_energy(displacement);
        const auto placed = local_model.get_instance("second").get_nodes() + displacement.slice(0, 12).reshape({4, 3});
        const auto triangles = torch::tensor({{0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {0, 3, 2}}, torch::kLong);
        const auto vertices = placed.index_select(0, triangles.flatten()).reshape({4, 3, 3});
        const auto reference_energy =
            -.7 / 6. * (vertices.select(1, 0) * torch::cross(vertices.select(1, 1), vertices.select(1, 2), 1)).sum();
        TORCH_CHECK(torch::allclose(energy, reference_energy, 1e-12, 1e-12));
        const auto actual_gradient =
            torch::autograd::grad({energy}, {nodes, rotation, translation, displacement}, {}, true);
        const auto reference_gradient =
            torch::autograd::grad({reference_energy}, {nodes, rotation, translation, displacement}, {}, true);
        for (std::size_t index = 0; index < actual_gradient.size(); ++index)
        {
            TORCH_CHECK(torch::allclose(actual_gradient[index], reference_gradient[index], 1e-10, 1e-10));
        }

        auto queried_rotation = local_model.get_instance("second").get_rotation_matrix();
        queried_rotation.zero_();
        TORCH_CHECK(torch::allclose(local_model.get_instance("second").get_rotation_matrix(), matrix));
        const auto old_worker = controller.get_assembly().shallow_copy(torch::kCPU, false);
        const auto &old_pressure = dynamic_cast<const Pressure &>(old_worker->get_load("p1"));
        const auto worker_surface = old_worker->get_part("part").get_surfaces("closed").front();
        TORCH_CHECK(worker_surface != bound && old_pressure.get_surfaces().front() == worker_surface);
        TORCH_CHECK(old_pressure.get_force(zero).m_indices.is_same(first_force.m_indices));

        // A failed rebuild leaves the previous worker and its active loads intact.
        controller.get_definition().set_part_parameters("part", PartParameters(-nodes));
        auto &invalid = controller.initialize();
        bool rejected = false;
        try
        {
            invalid.prepare();
        }
        catch (const c10::Error &)
        {
            rejected = true;
        }
        TORCH_CHECK(rejected && !invalid.is_prepared());
        TORCH_CHECK(!invalid.get_load("p1").has_parameters() && !invalid.get_load("p2").has_parameters());
        TORCH_CHECK(old_worker->is_prepared() && old_pressure.has_parameters());

        controller.get_definition().set_part_parameters("part", PartParameters(nodes * 1.1));
        auto &rebuilt = controller.initialize();
        rebuilt.prepare();
        rebuilt.apply(nullptr, condition, 1.);
        const auto refreshed = rebuilt.get_part("part").get_surfaces("closed");
        TORCH_CHECK(refreshed.front() != shared.front());
        TORCH_CHECK(torch::allclose(refreshed.front()->m_nodes,
                                    1.1 * nodes.index_select(0, triangles.flatten()).reshape({4, 3, 3})));
        TORCH_CHECK(std::abs(old_pressure.get_potential_energy(zero).item<double>() + .7 / 6.) < 1e-12);
        const auto &first_updated = dynamic_cast<const Pressure &>(rebuilt.get_load("p1"));
        const auto &second_updated = dynamic_cast<const Pressure &>(rebuilt.get_load("p2"));
        TORCH_CHECK(first_updated.get_surfaces().front() == refreshed.front());
        TORCH_CHECK(second_updated.get_surfaces().front() == refreshed.front());
        TORCH_CHECK(std::abs(first_updated.get_potential_energy(zero).item<double>() + .7 / 6. * 1.1 * 1.1 * 1.1) <
                    1e-12);

        PartDefinition changed_definition(rebuilt.get_part("part").get_parameters());
        changed_definition.add_element(C3D4Definition(std::vector<std::vector<int64_t>>{{0, 1, 2, 3}}, material),
                                       "tet");
        changed_definition.add_surface(SurfaceDefinition({{"tet", {0}, 2}}), "closed");
        const auto changed_assembly = test::mesh_assembly(std::move(changed_definition));
        changed_assembly->prepare();
        const auto *changed_part = &changed_assembly->get_part("part");
        TORCH_CHECK(changed_part->get_surfaces("closed").front() != refreshed.front());
        TORCH_CHECK(changed_part->get_surfaces("closed").front()->m_nodes.size(0) == 1);
        TORCH_CHECK(refreshed.front()->m_nodes.size(0) == 4);
    }
} // namespace

/// Verifies the pre-refactor Abaqus surface selections and all four face integration types.
///
/// @return Zero after label, winding, volume, force, tangent and sensitivity checks succeed.
int main()
{
    using namespace torchfea;
    check_surface_registration();
    check_part_surface_sharing();
    const auto tet = torch::tensor({{0., 0., 0.}, {1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}, torch::kDouble);
    const auto wedge = torch::tensor(
        {{0., 0., -1.}, {1., 0., -1.}, {0., 1., -1.}, {0., 0., 1.}, {1., 0., 1.}, {0., 1., 1.}}, torch::kDouble);
    const auto hex = torch::tensor({{-1., -1., -1.},
                                    {1., -1., -1.},
                                    {1., 1., -1.},
                                    {-1., 1., -1.},
                                    {-1., -1., 1.},
                                    {1., -1., 1.},
                                    {1., 1., 1.},
                                    {-1., 1., 1.}},
                                   torch::kDouble);
    check<C3D4Definition>(tet, {}, {{0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {0, 3, 2}}, 1. / 6., -.11287533202680786);
    check<C3D6Definition>(wedge, {}, {{0, 2, 1}, {3, 4, 5}, {0, 1, 4, 3}, {1, 2, 5, 4}, {2, 0, 3, 5}}, 1.,
                          -.70002382007013597);
    check<C3D8Definition>(hex, {}, {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {0, 4, 7, 3}},
                          8., -5.5938274227567826);
    check<C3D10Definition>(tet, {{0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 3}, {2, 3}},
                           {{0, 2, 1, 6, 5, 4}, {0, 1, 3, 4, 8, 7}, {1, 2, 3, 5, 9, 8}, {0, 3, 2, 7, 9, 6}}, 1. / 6.,
                           -.10790802213877529);
    // S1 follows edges 0-2, 2-1, 1-0, so its midside nodes are 8, 7, 6.
    check<C3D15Definition>(wedge, {{0, 1}, {1, 2}, {2, 0}, {3, 4}, {4, 5}, {5, 3}, {0, 3}, {1, 4}, {2, 5}},
                           {{0, 2, 1, 8, 7, 6},
                            {3, 4, 5, 9, 10, 11},
                            {0, 1, 4, 3, 6, 13, 9, 12},
                            {1, 2, 5, 4, 7, 14, 10, 13},
                            {2, 0, 3, 5, 8, 12, 11, 14}},
                           1., -.6872235966969564);
    check<C3D20Definition>(
        hex, {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6}, {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}},
        {{0, 3, 2, 1, 11, 10, 9, 8},
         {4, 5, 6, 7, 12, 13, 14, 15},
         {0, 1, 5, 4, 8, 17, 12, 16},
         {1, 2, 6, 5, 9, 18, 13, 17},
         {2, 3, 7, 6, 10, 19, 14, 18},
         {0, 4, 7, 3, 16, 15, 19, 11}},
        8., -5.5773647609681802);
}
