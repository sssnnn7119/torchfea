#include "controller.h"
#include "model/assembler.h"
#include "model/elements/dimension3/c3d4.h"
#include "model/elements/materials/linear_elastic.h"

#include <c10/util/Exception.h>
#include <torch/csrc/autograd/autograd.h>

#include <utility>
#include <type_traits>

namespace
{
    static_assert(!std::is_copy_constructible_v<torchfea::PartDefinition>);
    static_assert(!std::is_copy_assignable_v<torchfea::PartDefinition>);
    static_assert(std::is_nothrow_move_constructible_v<torchfea::PartDefinition>);
    static_assert(std::is_nothrow_move_assignable_v<torchfea::PartDefinition>);

    /// Verifies exclusive element ownership and definition transfer through the common component protocol.
    void check_definition_ownership()
    {
        using namespace torchfea;
        const auto nodes = torch::cat({torch::zeros({1, 3}, torch::kDouble), torch::eye(3, torch::kDouble)});
        const auto material = std::make_shared<LinearElastic>(
            LinearElasticDefinition{}, LinearElasticParameters(torch::tensor(10.), torch::tensor(.25)));
        auto element = std::make_unique<C3D4>(ElementDefinition({1}, {{0, 1, 2, 3}}, material));
        const auto *source = element.get();
        PartDefinition definition;
        definition.m_elements.emplace("tet", std::move(element));
        Part part(std::move(definition), PartParameters(nodes));
        TORCH_CHECK(!element && part.get_definition().m_elements.at("tet").get() == source);

        PartDefinition replacement;
        auto new_element = std::make_unique<C3D4>(ElementDefinition({2}, {{0, 1, 2, 3}}, material));
        const auto *expected = new_element.get();
        replacement.m_elements.emplace("replacement", std::move(new_element));
        Component &component = part;
        component.set_definition(std::move(replacement));
        TORCH_CHECK(part.get_definition().m_elements.size() == 1);
        TORCH_CHECK(part.get_definition().m_elements.at("replacement").get() == expected);
        TORCH_CHECK(torch::equal(part.get_nodes(), nodes));

        bool rejected = false;
        try
        {
            component.set_definition(LinearElasticDefinition{});
        }
        catch (const c10::Error &)
        {
            rejected = true;
        }
        TORCH_CHECK(rejected && part.get_definition().m_elements.at("replacement").get() == expected);
    }

    /// Verifies that an instance retains its directly referenced part without a name registry.
    void check_direct_part_lifetime()
    {
        using namespace torchfea;
        std::weak_ptr<Part> weak_part;
        {
            auto part = std::make_shared<Part>(PartDefinition{},
                                               PartParameters(torch::zeros({1, 3}, torch::kDouble)));
            const auto *expected = part.get();
            weak_part = part;
            AssemblyDefinition definition;
            definition.m_instances.emplace("instance", std::pair{std::make_unique<InstanceDefinition>(part),
                                                                 std::make_unique<InstanceParameters>()});
            FEAController controller(std::move(definition));
            part.reset();
            TORCH_CHECK(!weak_part.expired());
            const auto &instance = controller.get_assembler().get_instance("instance");
            TORCH_CHECK(&instance.get_part() == expected);
            TORCH_CHECK(instance.get_part_runtime() == instance.get_part().get_runtime());
            controller.get_solver().add_step({"root", {}, {}});
            TORCH_CHECK(controller.solve().front().m_converged);
        }
        TORCH_CHECK(weak_part.expired());
    }

    /// Verifies isolation of constructor inputs, setter inputs and queried parameter fields.
    void check_parameter_isolation()
    {
        auto nodes = torch::zeros({4, 3}, torch::kDouble);
        torchfea::PartParameters parameters(nodes);
        nodes.fill_(1.);
        TORCH_CHECK(parameters.m_nodes.eq(0.).all().item<bool>());

        torchfea::Part part(torchfea::PartDefinition{}, parameters);
        parameters.m_nodes.fill_(2.);
        TORCH_CHECK(part.get_parameters().m_nodes.eq(0.).all().item<bool>());
        auto queried = part.get_parameters();
        queried.m_nodes.fill_(3.);
        TORCH_CHECK(part.get_parameters().m_nodes.eq(0.).all().item<bool>());

        part.set_parameters(parameters);
        parameters.m_nodes.fill_(4.);
        TORCH_CHECK(part.get_parameters().m_nodes.eq(2.).all().item<bool>());
    }

    /// Verifies gradients through all material fields after constructor and setter copies.
    void check_parameter_gradients()
    {
        const auto young_modulus = torch::tensor(10., torch::kDouble).requires_grad_(true);
        const auto poisson_ratio = torch::tensor(.25, torch::kDouble).requires_grad_(true);
        std::unique_ptr<torchfea::LinearElastic> material;
        {
            const torch::NoGradGuard guard;
            material = std::make_unique<torchfea::LinearElastic>(
                torchfea::LinearElasticDefinition{},
                torchfea::LinearElasticParameters(young_modulus, poisson_ratio));
        }
        const auto deformation = (torch::eye(3, torch::kDouble) * 1.05).reshape({1, 1, 3, 3});
        const auto energy = material->strain_energy_density_C3(deformation).sum();
        const auto gradients = torch::autograd::grad({energy}, {young_modulus, poisson_ratio});
        TORCH_CHECK(torch::allclose(gradients[0], energy / young_modulus, 1e-12, 1e-12));
        TORCH_CHECK(gradients[1].isfinite().item<bool>() && gradients[1].abs().item<double>() > 0.);

        const auto updated_modulus = young_modulus * 2.;
        torchfea::LinearElasticParameters parameters(updated_modulus, poisson_ratio);
        {
            const torch::NoGradGuard guard;
            material->set_parameters(parameters);
            parameters.m_E.zero_();
            parameters.m_nu.zero_();
            auto queried = material->get_parameters();
            queried.m_E.zero_();
            queried.m_nu.zero_();
        }
        const auto updated_energy = material->strain_energy_density_C3(deformation).sum();
        const auto updated_gradient = torch::autograd::grad({updated_energy}, {young_modulus}).front();
        TORCH_CHECK(torch::allclose(updated_energy, energy * 2., 1e-12, 1e-12));
        TORCH_CHECK(torch::allclose(updated_gradient, updated_energy / young_modulus, 1e-12, 1e-12));
    }

    /// Verifies single-runtime ownership, stable references and source-input lifetime.
    void check_controller_lifetime()
    {
        std::weak_ptr<torchfea::Part> source_part;
        {
            auto part = std::make_shared<torchfea::Part>(
                torchfea::PartDefinition{}, torchfea::PartParameters(torch::zeros({1, 3}, torch::kDouble)));
            source_part = part;
            torchfea::FEAController controller(torchfea::AssemblyDefinition{}, {{"part", part}});
            auto &runtime = controller.get_assembler();
            part.reset();
            TORCH_CHECK(!source_part.expired());
            TORCH_CHECK(&controller.get_assembler() == &runtime);
            TORCH_CHECK(&std::as_const(controller).get_assembler() == &runtime);
            const auto revision = runtime.get_revision();
            runtime.update();
            TORCH_CHECK(&controller.get_assembler() == &runtime && runtime.get_revision() == revision + 1);
            TORCH_CHECK(std::as_const(controller).get_assembly().get_definition().m_instances.empty());
            controller.get_solver().add_step({"root", {}, {}});
            const auto states = controller.solve(runtime.get_initial_gc());
            TORCH_CHECK(states.size() == 1 && states.front().m_converged);
            TORCH_CHECK(std::as_const(controller).get_solver().get_step("root").m_gc.defined());

            const auto *const accepted_solver = &controller.get_solver();
            bool rejected = false;
            try
            {
                controller.set_solver(nullptr);
            }
            catch (const c10::Error &)
            {
                rejected = true;
            }
            TORCH_CHECK(rejected && &controller.get_solver() == accepted_solver);

            torchfea::FEAController other_controller(torchfea::AssemblyDefinition{}, {});
            TORCH_CHECK(&other_controller.get_assembler() != &runtime);
            other_controller.get_solver().add_step({"independent", {}, {}});
            TORCH_CHECK(other_controller.solve().front().m_converged);
            TORCH_CHECK(controller.get_solver().get_step("root").m_gc.defined());
        }
        TORCH_CHECK(source_part.expired());
    }

    /// Creates two placements of one shared part for independent cache verification.
    ///
    /// @param[in] p_part Shared source mesh directly referenced by both placements.
    /// @return Fresh assembly inputs with separate identity and rotated placements.
    torchfea::AssemblyDefinition make_instance_definition(const std::shared_ptr<torchfea::Part> &p_part)
    {
        torchfea::AssemblyDefinition definition;
        definition.m_instances.emplace("first",
                                       std::pair{std::make_unique<torchfea::InstanceDefinition>(p_part),
                                                 std::make_unique<torchfea::InstanceParameters>()});
        definition.m_instances.emplace("second",
                                       std::pair{std::make_unique<torchfea::InstanceDefinition>(p_part),
                                                 std::make_unique<torchfea::InstanceParameters>(
                                                     torch::tensor({2., 0., 0.}, torch::kDouble),
                                                     torch::tensor({0., 0., .2}, torch::kDouble))});
        return definition;
    }

    /// Verifies independent element geometry, numbering and material caches across instances and assemblers.
    void check_instance_runtimes()
    {
        const auto nodes = torch::cat({torch::zeros({1, 3}, torch::kDouble), torch::eye(3, torch::kDouble)});
        const auto material = std::make_shared<torchfea::LinearElastic>(
            torchfea::LinearElasticDefinition{},
            torchfea::LinearElasticParameters(torch::tensor(10., torch::kDouble),
                                              torch::tensor(.25, torch::kDouble)));
        torchfea::PartDefinition mesh;
        mesh.m_elements.emplace("tet", std::make_unique<torchfea::C3D4>(
                                           torchfea::ElementDefinition({0}, {{0, 1, 2, 3}}, material)));
        const auto part = std::make_shared<torchfea::Part>(std::move(mesh), torchfea::PartParameters(nodes));
        torchfea::FEAController controller(make_instance_definition(part), {{"part", part}});
        auto *const runtime = &controller.get_assembler();
        const auto &first = runtime->get_instance("first");
        const auto &second = runtime->get_instance("second");
        TORCH_CHECK(&first.get_part() == part.get() && &second.get_part() == part.get());
        TORCH_CHECK(first.get_part_runtime() == second.get_part_runtime());
        TORCH_CHECK(first.get_part_runtime()->m_elements.size() == 1);
        const auto reference_snapshot = first.get_part_runtime();

        const auto trial = (torch::arange(24, torch::kDouble).sin() * .02).requires_grad_(true);
        const auto direction = torch::arange(24, torch::kDouble).cos();
        const auto energy = runtime->total_potential_energy(trial);
        const auto gradient = torch::autograd::grad({energy}, {trial}, {}, true, true).front();
        const auto response = runtime->assemble_rgc_system(trial);
        TORCH_CHECK(torch::allclose(response.m_force, gradient, 1e-10, 1e-10));
        const auto tangent = torch::zeros_like(trial).index_add(
            0, response.m_indices[0], response.m_values * direction.index_select(0, response.m_indices[1]));
        const auto curvature =
            torch::autograd::grad({(gradient * direction).sum()}, {trial}, {}, true).front();
        TORCH_CHECK(torch::allclose(tangent, curvature, 1e-10, 1e-10));
        const auto difference = (runtime->assemble_rgc_force(trial.detach() + 1e-6 * direction) -
                                 runtime->assemble_rgc_force(trial.detach() - 1e-6 * direction)) /
                                2e-6;
        TORCH_CHECK(torch::allclose(tangent, difference, 1e-7, 1e-8));
        auto coordinates = runtime->get_initial_gc();
        coordinates.slice(0, 0, 12).copy_(torch::arange(12, torch::kDouble) * .001);
        const auto system = runtime->assemble_rgc_system(coordinates);
        TORCH_CHECK(system.m_force.slice(0, 0, 12).abs().max().item<double>() > 0.);
        TORCH_CHECK(system.m_force.slice(0, 12).eq(0.).all().item<bool>());
        TORCH_CHECK(
            (system.m_indices[0] / 12).floor().eq((system.m_indices[1] / 12).floor()).all().item<bool>());

        part->set_parameters(torchfea::PartParameters(nodes * 1.1));
        material->set_parameters(torchfea::LinearElasticParameters(torch::tensor(12., torch::kDouble),
                                                                   torch::tensor(.25, torch::kDouble)));
        torchfea::FEAController other_controller(make_instance_definition(part), {{"part", part}});
        auto *const other = &other_controller.get_assembler();
        TORCH_CHECK(runtime->get_instance("first").get_part_runtime() == reference_snapshot);
        TORCH_CHECK(other->get_instance("first").get_part_runtime() != reference_snapshot);
        TORCH_CHECK(torch::allclose(runtime->assemble_rgc_force(coordinates), system.m_force));
        TORCH_CHECK(!torch::allclose(other->assemble_rgc_force(coordinates), system.m_force));
        runtime->update();
        TORCH_CHECK(torch::allclose(runtime->assemble_rgc_force(coordinates),
                                    other->assemble_rgc_force(coordinates)));

        torchfea::AssemblyDefinition invalid_definition;
        invalid_definition.m_reference_points.emplace(
            "missing_position", std::pair{std::make_unique<torchfea::ReferencePointDefinition>(),
                                          std::unique_ptr<const torchfea::ReferencePointParameters>{}});
        controller.get_assembly().set_definition(std::move(invalid_definition));
        const auto revision = runtime->get_revision();
        const auto accepted_force = runtime->assemble_rgc_force(coordinates);
        bool rejected = false;
        try
        {
            runtime->update();
        }
        catch (const c10::Error &)
        {
            rejected = true;
        }
        TORCH_CHECK(rejected && runtime->get_revision() == revision);
        TORCH_CHECK(torch::allclose(runtime->assemble_rgc_force(coordinates), accepted_force));
    }
} // namespace

/// Runs parameter ownership, autograd and component-runtime regression checks.
///
/// @return Zero after all checks succeed; failed checks raise a Torch exception.
int main()
{
    check_definition_ownership();
    check_direct_part_lifetime();
    check_parameter_isolation();
    check_parameter_gradients();
    check_instance_runtimes();
    check_controller_lifetime();
}
