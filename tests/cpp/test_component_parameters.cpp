#include "controller.h"
#include "assembly/assembly.h"
#include "assembly/loads/pressure.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/dimension3/surfaces/base_surface.h"
#include "part/elements/materials/linear_elastic.h"

#include <c10/util/Exception.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/cuda.h>

#include <utility>
#include <type_traits>
#include <vector>

namespace
{
    static_assert(!std::is_copy_constructible_v<torchfea::PartDefinition>);
    static_assert(!std::is_copy_assignable_v<torchfea::PartDefinition>);
    static_assert(std::is_nothrow_move_constructible_v<torchfea::PartDefinition>);
    static_assert(std::is_nothrow_move_assignable_v<torchfea::PartDefinition>);
    static_assert(!std::is_copy_constructible_v<torchfea::Assembly>);
    static_assert(!std::is_move_constructible_v<torchfea::Assembly>);
    static_assert(!std::is_copy_assignable_v<torchfea::Assembly>);
    static_assert(!std::is_move_assignable_v<torchfea::Assembly>);
    static_assert(std::is_base_of_v<torchfea::ComponentRuntime, torchfea::EnergyProvider>);
    static_assert(!std::is_base_of_v<torchfea::Component, torchfea::EnergyProvider>);

    /// Checks whether a const model lookup reports a device slot as absent.
    ///
    /// @param[in] p_model Model or assembly whose registered runtime is queried.
    /// @param[in] p_device Previously requested calculation device.
    /// @return True if the device slot has been released.
    template <class Model>
    bool missing_runtime(const Model &p_model, torch::Device p_device)
    {
        try
        {
            (void)p_model.get_runtime(p_device);
            return false;
        }
        catch (const std::out_of_range &)
        {
            return true;
        }
    }

    /// Test-only point spring acting on a single displacement coordinate.
    class PointSpringRuntime final : public torchfea::BaseElementRuntime
    {
    public:
        /// Places the spring on one coordinate of the supplied mesh.
        PointSpringRuntime(const torch::Tensor &p_nodes, int64_t p_index)
            : m_index(torch::tensor({p_index}, p_nodes.options().dtype(torch::kLong)))
        {
            this->m_device = p_nodes.device();
        }

        /// Returns the single spring in this block.
        int64_t get_num_elements() const override { return 1; }

        /// Returns the single attachment node.
        int64_t get_num_nodes_per_element() const override { return 1; }

        /// Evaluates the unit spring energy.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override
        {
            return p_rgc.index_select(0, this->m_index).square().sum() / 2;
        }

        /// Evaluates the restoring force at the attachment coordinate.
        torchfea::ForceContribution get_force(const torch::Tensor &p_rgc) const override
        {
            return {this->m_index, p_rgc.index_select(0, this->m_index)};
        }

        /// Returns the spring force and unit tangent.
        torchfea::ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override
        {
            return {this->get_force(p_rgc), torch::stack({this->m_index, this->m_index}),
                    torch::ones({1}, p_rgc.options())};
        }

    private:
        torch::Tensor m_index; ///< Full coordinate of the attachment.
    };

    /// Point element exercising part construction independently of the solid element hierarchy.
    class PointSpring final : public torchfea::TypedComponent<torchfea::ElementDefinition,
                                                              torchfea::EmptyParameters, PointSpringRuntime, torchfea::BaseElement>
    {
    public:
        using TypedComponent::TypedComponent;

        /// A point spring has no boundary faces.
        std::span<const std::span<const int64_t>> get_surface_nodes() const override { return {}; }

        /// Builds a spring on its part-local coordinate and links it into the device tree.
        std::shared_ptr<const torchfea::BaseElementRuntime> build_runtimes(
            const torch::Tensor &p_nodes, int64_t p_offset, torchfea::RuntimeBuild &p_build) override
        {
            const auto index = p_offset + 3 * this->get_definition().m_elems.at(0).at(0);
            return this->_link_runtime(p_build, std::make_shared<PointSpringRuntime>(p_nodes, index));
        }
    };

    /// Verifies that PartRuntime dispatches a non-solid block to its own runtime constructor.
    void check_point_element_dispatch()
    {
        using namespace torchfea;
        PartDefinition definition;
        definition.m_elements.emplace("spring", std::make_shared<PointSpring>(
                                                    ElementDefinition({1}, {{1}}, nullptr)));
        Part part(std::move(definition), PartParameters(torch::zeros({2, 3}, torch::kDouble)));
        const auto runtime = part.build_runtimes();
        const auto &spring = *runtime->m_elements_runtimes.at("spring");
        TORCH_CHECK(spring.get_num_nodes_per_element() == 1);
        TORCH_CHECK(spring.get_potential_energy(torch::arange(6, torch::kDouble)).item<double>() == 4.5);
    }

    /// Verifies shared element ownership and definition transfer through the common component protocol.
    void check_definition_ownership()
    {
        using namespace torchfea;
        const auto nodes = torch::cat({torch::zeros({1, 3}, torch::kDouble), torch::eye(3, torch::kDouble)});
        const auto material = std::make_shared<LinearElastic>(
            LinearElasticDefinition{}, LinearElasticParameters(torch::tensor(10.), torch::tensor(.25)));
        auto element = std::make_shared<C3D4>(ElementDefinition({1}, {{0, 1, 2, 3}}, material));
        PartDefinition definition;
        definition.m_elements.emplace("tet", element);
        Part part(std::move(definition), PartParameters(nodes));
        TORCH_CHECK(part.get_definition().m_elements.at("tet") == element);

        const Component &component = part;
        static_assert(std::is_same_v<decltype(part.get_definition()), const PartDefinition &>);
        TORCH_CHECK(&component.get_definition() == &part.get_definition());
        part.set_parameters(PartParameters(nodes * 2));
        TORCH_CHECK(part.get_definition().m_elements.at("tet") == element);
        TORCH_CHECK(torch::equal(part.get_nodes(), nodes * 2));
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
            const auto &instance = controller.get_assembly().get_runtime().get_instance("instance");
            TORCH_CHECK(&instance.get_part() == expected);
            TORCH_CHECK(instance.get_part_runtime() == instance.get_part().get_shared_runtime());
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
        material->build_runtimes();
        const auto deformation = (torch::eye(3, torch::kDouble) * 1.05).reshape({1, 1, 3, 3});
        const auto energy = material->get_runtime().strain_energy_density_C3(deformation).sum();
        const auto original_response = material->get_runtime().material_Constitutive_C3(deformation, true);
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
        TORCH_CHECK(
            torch::allclose(material->get_runtime().strain_energy_density_C3(deformation).sum(), energy));
        const auto retained_response = material->get_runtime().material_Constitutive_C3(deformation, true);
        TORCH_CHECK(torch::allclose(retained_response.first, original_response.first));
        TORCH_CHECK(torch::allclose(retained_response.second, original_response.second));
        material->build_runtimes();
        const auto updated_energy = material->get_runtime().strain_energy_density_C3(deformation).sum();
        const auto updated_response = material->get_runtime().material_Constitutive_C3(deformation, true);
        const auto updated_gradient = torch::autograd::grad({updated_energy}, {young_modulus}).front();
        TORCH_CHECK(torch::allclose(updated_energy, energy * 2., 1e-12, 1e-12));
        TORCH_CHECK(torch::allclose(updated_gradient, updated_energy / young_modulus, 1e-12, 1e-12));
        TORCH_CHECK(torch::allclose(updated_response.first, original_response.first * 2., 1e-12, 1e-12));
        TORCH_CHECK(torch::allclose(updated_response.second, original_response.second * 2., 1e-12, 1e-12));
    }

    /// Verifies isolated pressure and reference-point runtime inputs and their design gradients.
    void check_runtime_parameter_copies()
    {
        using namespace torchfea;
        const auto nodes = torch::cat({torch::zeros({1, 3}, torch::kDouble), torch::eye(3, torch::kDouble)});
        const auto material = std::make_shared<LinearElastic>(
            LinearElasticDefinition{},
            LinearElasticParameters(torch::tensor(10., torch::kDouble), torch::tensor(.25, torch::kDouble)));
        PartDefinition mesh;
        mesh.m_elements.emplace("tet",
                                std::make_shared<C3D4>(ElementDefinition({0}, {{0, 1, 2, 3}}, material)));
        mesh.m_surfaces.emplace("closed", std::vector<std::pair<std::vector<int64_t>, int64_t>>{
                                              {{0}, 0}, {{0}, 1}, {{0}, 2}, {{0}, 3}});
        const auto part = std::make_shared<Part>(std::move(mesh), PartParameters(nodes));
        AssemblyDefinition definition;
        definition.m_instances.emplace("instance", std::pair{std::make_unique<InstanceDefinition>(part),
                                                             std::make_unique<InstanceParameters>()});
        Assembly assembly(std::move(definition));
        const auto &runtime = assembly.get_runtime();
        const auto coordinates = runtime.gc_to_rgc(runtime.get_initial_gc());
        Pressure pressure(PressureDefinition("instance", "closed"),
                          PressureParameters(torch::tensor(.7, torch::kDouble)));
        pressure.build_runtimes(runtime);
        BaseLoad &load_model = pressure;
        const auto initial_energy = std::as_const(load_model).get_runtime().get_potential_energy(coordinates);
        const auto initial_response = pressure.get_runtime().get_force_and_tangent(coordinates);
        PressureRuntime direct(pressure.get_definition(), pressure.get_parameters(), runtime);
        TORCH_CHECK(torch::allclose(direct.get_potential_energy(coordinates), initial_energy));
        const auto surface = direct.get_surfaces().front();
        direct.set_work_condition(PressureParameters(torch::tensor(1.4, torch::kDouble)));
        TORCH_CHECK(direct.get_surfaces().front() == surface);
        TORCH_CHECK(torch::allclose(direct.get_potential_energy(coordinates), initial_energy * 2.));
        pressure.set_parameters(PressureParameters(torch::tensor(1.4, torch::kDouble)));
        TORCH_CHECK(
            torch::allclose(pressure.get_runtime().get_potential_energy(coordinates), initial_energy));
        pressure.build_runtimes(runtime);
        TORCH_CHECK(
            torch::allclose(pressure.get_runtime().get_potential_energy(coordinates), initial_energy * 2.));

        const auto magnitude = torch::tensor(2.1, torch::kDouble).requires_grad_(true);
        PressureParameters target(magnitude);
        BaseLoadRuntime &load = load_model.get_runtime();
        load.set_work_condition(target);
        {
            const torch::NoGradGuard guard;
            target.m_pressure.zero_();
        }
        const auto applied_energy = pressure.get_runtime().get_potential_energy(coordinates);
        const auto applied_response = pressure.get_runtime().get_force_and_tangent(coordinates);
        TORCH_CHECK(torch::allclose(applied_energy, initial_energy * 3.));
        TORCH_CHECK(pressure.get_parameters().m_pressure.item<double>() == 1.4);
        TORCH_CHECK(
            torch::allclose(applied_response.m_force.m_values, initial_response.m_force.m_values * 3.));
        TORCH_CHECK(torch::allclose(applied_response.m_values, initial_response.m_values * 3.));
        const auto gradient = torch::autograd::grad({applied_energy}, {magnitude}).front();
        TORCH_CHECK(torch::allclose(gradient, applied_energy / magnitude, 1e-12, 1e-12));

        const auto position = torch::tensor({.1, .2, .3}, torch::kDouble).requires_grad_(true);
        ReferencePoint point(ReferencePointDefinition{}, ReferencePointParameters(position));
        point.build_runtimes(runtime);
        point.set_parameters(ReferencePointParameters(position * 2.));
        TORCH_CHECK(torch::allclose(point.get_runtime().get_node(), position));
        point.build_runtimes(runtime);
        {
            const torch::NoGradGuard guard;
            auto queried = point.get_runtime().get_node();
            queried.zero_();
        }
        TORCH_CHECK(torch::allclose(point.get_runtime().get_node(), position * 2.));
        const auto position_gradient =
            torch::autograd::grad({point.get_runtime().get_node().sum()}, {position}).front();
        TORCH_CHECK(torch::allclose(position_gradient, torch::full_like(position, 2.)));
    }

    /// Verifies standalone element and material calculations after their source models are destroyed.
    void check_standalone_runtimes()
    {
        using namespace torchfea;
        const auto modulus = torch::tensor(10., torch::kDouble).requires_grad_(true);
        const auto nodes = torch::cat({torch::zeros({1, 3}, torch::kDouble), torch::eye(3, torch::kDouble)});
        std::weak_ptr<LinearElastic> source_material;
        std::unique_ptr<Element3DRuntime> runtime;
        {
            const auto material = std::make_shared<LinearElastic>(
                LinearElasticDefinition{},
                LinearElasticParameters(modulus, torch::tensor(.25, torch::kDouble)));
            source_material = material;
            C3D4 element(ElementDefinition({0}, {{0, 1, 2, 3}}, material));
            element.build_runtimes(nodes, 0);
            runtime = std::make_unique<Element3DRuntime>(std::move(element.get_runtime()));
        }
        TORCH_CHECK(source_material.expired());
        TORCH_CHECK(runtime->get_num_elements() == 1 && runtime->get_num_nodes_per_element() == 4);
        const auto displacement = (torch::arange(12, torch::kDouble).sin() * .02).requires_grad_(true);
        const auto direction = torch::arange(12, torch::kDouble).cos();
        const auto energy = runtime->get_potential_energy(displacement);
        const auto gradients = torch::autograd::grad({energy}, {displacement, modulus}, {}, true, true);
        const auto response = runtime->get_force_and_tangent(displacement);
        const auto force = torch::zeros_like(displacement)
                               .index_add(0, response.m_force.m_indices, response.m_force.m_values);
        TORCH_CHECK(torch::allclose(force, gradients[0], 1e-12, 1e-12));
        TORCH_CHECK(torch::allclose(gradients[1], energy / modulus, 1e-12, 1e-12));
        const auto tangent =
            torch::zeros_like(displacement)
                .index_add(0, response.m_indices[0],
                           response.m_values * direction.index_select(0, response.m_indices[1]));
        const auto curvature =
            torch::autograd::grad({gradients[0].dot(direction)}, {displacement}, {}, true).front();
        TORCH_CHECK(torch::allclose(tangent, curvature, 1e-12, 1e-12));
    }

    /// Verifies that an assembly owns its runtime and source inputs independently of a controller.
    void check_assembly_lifetime()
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
            Assembly assembly(std::move(definition));
            const auto initial_revision = assembly.get_runtime().get_revision();
            part.reset();
            TORCH_CHECK(!weak_part.expired() && initial_revision == 0);
            assembly.build_runtimes();
            const auto &runtime = assembly.get_runtime();
            TORCH_CHECK(runtime.get_revision() == initial_revision + 1);
            TORCH_CHECK(&runtime.get_instance("instance").get_part() == expected);
            TORCH_CHECK(runtime.get_instance("instance").get_num_rgc_dofs() == 3);
            TORCH_CHECK(&std::as_const(assembly).get_runtime() == &runtime);

            StaticImplicitSolver solver;
            solver.add_step({"root", {}, {}});
            TORCH_CHECK(solver.solve(assembly).front().m_converged);

            const auto &solved = assembly.get_runtime();
            const auto solved_revision = solved.get_revision();
            TORCH_CHECK(&solved.get_instance("instance").get_part() == expected);
            assembly.build_runtimes();
            const auto &rebuilt = assembly.get_runtime();
            TORCH_CHECK(rebuilt.get_revision() == solved_revision + 1);
            TORCH_CHECK(rebuilt.gc_to_rgc(rebuilt.get_initial_gc()).numel() == 3);
            TORCH_CHECK(!weak_part.expired());
        }
        TORCH_CHECK(weak_part.expired());
    }

    /// Verifies solver and model ownership, runtime rebuilds and source-input lifetime.
    void check_controller_lifetime()
    {
        std::weak_ptr<torchfea::Part> source_part;
        {
            auto part = std::make_shared<torchfea::Part>(
                torchfea::PartDefinition{}, torchfea::PartParameters(torch::zeros({1, 3}, torch::kDouble)));
            source_part = part;
            const auto *expected = part.get();
            torchfea::FEAController controller(torchfea::AssemblyDefinition{}, {{"part", part}});
            auto &runtime = controller.get_assembly().get_runtime();
            part.reset();
            TORCH_CHECK(!source_part.expired());
            TORCH_CHECK(&controller.get_part("part") == expected);
            TORCH_CHECK(&std::as_const(controller).get_part("part") == expected);
            TORCH_CHECK(&controller.get_assembly().get_runtime() == &runtime);
            TORCH_CHECK(&std::as_const(controller).get_assembly().get_runtime() == &runtime);
            const auto revision = runtime.get_revision();
            controller.get_assembly().build_runtimes();
            const auto &rebuilt = controller.get_assembly().get_runtime();
            TORCH_CHECK(rebuilt.get_revision() == revision + 1);
            TORCH_CHECK(std::as_const(controller).get_assembly().get_definition().m_instances.empty());
            TORCH_CHECK(!source_part.expired() && &controller.get_part("part") == expected);
            controller.get_solver().add_step({"root", {}, {}});
            const auto states = controller.solve(rebuilt.get_initial_gc());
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
            TORCH_CHECK(&other_controller.get_assembly().get_runtime() != &controller.get_assembly().get_runtime());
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

    /// Verifies CPU model inputs and consistently placed runtime copies preserve their gradients.
    void check_runtime_devices()
    {
        using namespace torchfea;
        // A metadata-only material snapshot exercises a second device slot on CPU-only machines.
        LinearElastic material_slots(LinearElasticDefinition{},
                                     LinearElasticParameters(torch::tensor(10.), torch::tensor(.25)));
        material_slots.build_runtimes(torch::kCPU);
        const auto &cpu_slot = material_slots.get_runtime();
        material_slots.build_runtimes(torch::kMeta);
        TORCH_CHECK(&cpu_slot == &material_slots.get_runtime() && cpu_slot.get_device().is_cpu());
        const auto &meta_slot = material_slots.get_runtime(torch::kMeta);
        TORCH_CHECK(meta_slot.get_device() == meta_slot.m_E.device() && meta_slot.m_E.is_meta());
        material_slots.set_parameters(LinearElasticParameters(torch::tensor({20., 30.}), torch::tensor(.25)));
        material_slots.build_runtimes(torch::kMeta);
        TORCH_CHECK(material_slots.get_runtime().m_E.numel() == 1);
        TORCH_CHECK(material_slots.get_runtime(torch::kMeta).m_E.numel() == 2);
        material_slots.build_runtimes();
        TORCH_CHECK(material_slots.get_runtime().m_E[1].item<double>() == 30.);

        auto source = std::make_shared<Part>(PartDefinition{}, PartParameters(torch::zeros({1, 3}, torch::kDouble)));
        Assembly contexts(AssemblyDefinition{}, {{"part", source}});
        contexts.build_runtimes({torch::kCPU, torch::Device("cpu:0"), torch::kMeta});
        std::weak_ptr<const PartRuntime> old_cpu = source->get_shared_runtime();
        std::weak_ptr<const PartRuntime> old_meta = source->get_shared_runtime(torch::kMeta);
        StaticImplicitSolver cpu_solver;
        cpu_solver.add_step({"root", {}, {}});
        TORCH_CHECK(cpu_solver.solve(contexts).front().m_converged);
        TORCH_CHECK(old_cpu.expired() && old_meta.expired());
        TORCH_CHECK(missing_runtime(contexts, torch::kMeta) && missing_runtime(*source, torch::kMeta));
        TORCH_CHECK(contexts.get_runtime().get_device().is_cpu());
        std::vector<torch::Device> devices{torch::Device("cpu"), torch::Device("cpu:0")};
        if (torch::cuda::is_available())
        {
            devices.emplace_back("cuda");
            devices.push_back(torch::empty({0}, torch::TensorOptions().device(torch::kCUDA)).device());
        }
        for (const auto &requested : devices)
        {
            const auto nodes =
                torch::cat({torch::zeros({1, 3}, torch::kDouble), torch::eye(3, torch::kDouble)})
                    .to(requested)
                    .requires_grad_(true);
            const auto input_options = torch::TensorOptions().dtype(torch::kDouble).device(requested);
            const auto modulus = torch::tensor(10., input_options).requires_grad_(true);
            const auto poisson_ratio = torch::tensor(.25, input_options);
            const auto material = std::make_shared<LinearElastic>(
                LinearElasticDefinition{}, LinearElasticParameters(modulus, poisson_ratio));
            PartDefinition definition;
            definition.m_elements.emplace(
                "tet", std::make_shared<C3D4>(ElementDefinition({0}, {{0, 1, 2, 3}}, material)));
            definition.m_surfaces.emplace("face",
                                          std::vector<std::pair<std::vector<int64_t>, int64_t>>{{{0}, 2}});
            const auto part = std::make_shared<Part>(std::move(definition), PartParameters(nodes));
            TORCH_CHECK(part->get_nodes().device().is_cpu());
            TORCH_CHECK(material->get_parameters().m_E.device().is_cpu());
            TORCH_CHECK(material->get_parameters().m_nu.device().is_cpu());
            const InstanceParameters placement(torch::zeros({3}, input_options),
                                               torch::zeros({3}, input_options));
            const ReferencePointParameters point(nodes[0]);
            const auto pressure = torch::tensor(.7, input_options).requires_grad_(true);
            const PressureParameters target(pressure);
            TORCH_CHECK(placement.m_translation.device().is_cpu() && placement.m_rotation.device().is_cpu());
            TORCH_CHECK(point.m_node.device().is_cpu() && target.m_pressure.device().is_cpu());
            FEAController controller(make_instance_definition(part), {{"part", part}});
            const auto &runtime = controller.get_assembly().get_runtime(requested);
            const auto device = runtime.get_device();
            const auto snapshot = runtime.get_instance("first").get_part_runtime();
            TORCH_CHECK(device == runtime.get_initial_gc().device());
            TORCH_CHECK(device == snapshot->get_device() && device == snapshot->m_nodes.device());
            TORCH_CHECK(device == runtime.get_instance("first").get_device());
            TORCH_CHECK(device == runtime.get_instance("second").get_nodes().device());
            TORCH_CHECK(snapshot == runtime.get_instance("second").get_part_runtime());
            TORCH_CHECK(requested.is_cuda() ? device.has_index() : device == torch::Device("cpu"));
            if (requested.is_cuda() && requested.has_index())
            {
                TORCH_CHECK(device == requested);
            }
            const auto solid = std::dynamic_pointer_cast<const Element3DRuntime>(snapshot->m_elements_runtimes.at("tet"));
            TORCH_CHECK(solid && solid->get_device() == device && solid->m_quadrature.m_derivatives.device() == device);
            TORCH_CHECK(solid->m_quadrature.m_weights.device() == device);
            TORCH_CHECK(solid->m_jacobian.device() == device && solid->m_gradients.device() == device);
            const auto elastic = std::dynamic_pointer_cast<const LinearElasticRuntime>(solid->m_material_runtime);
            TORCH_CHECK(&runtime.get_part("part") == snapshot.get());
            TORCH_CHECK(&controller.get_assembly().get_instance("first").get_runtime(device) == &runtime.get_instance("first"));
            TORCH_CHECK(&part->get_definition().m_elements.at("tet")->get_runtime(device) == solid.get());
            TORCH_CHECK(&material->get_runtime(device) == elastic.get());
            TORCH_CHECK(elastic && elastic->get_device() == device && elastic->m_E.device() == device && elastic->m_nu.device() == device);
            const auto &surface = *snapshot->m_surfaces_runtimes.at("face").front();
            TORCH_CHECK(surface.get_device() == device && surface.m_nodes.device() == device && surface.m_shape.device() == device);
            TORCH_CHECK(surface.m_weights.device() == device && surface.m_indices.device() == device);
            Pressure load(PressureDefinition("first", "face"), target);
            load.build_runtimes(runtime);
            TORCH_CHECK(load.get_parameters().m_pressure.device().is_cpu());
            TORCH_CHECK(load.get_runtime(device).get_device() == device && load.get_runtime(device).m_pressure.device() == device);
            if (requested.is_cuda())
            {
                auto &cpu_context = controller.get_assembly().get_runtime(torch::kCPU);
                load.build_runtimes(cpu_context);
                load.set_parameters(PressureParameters(pressure * 2.));
                load.build_runtimes(runtime);
                TORCH_CHECK(torch::allclose(load.get_runtime().m_pressure, pressure.cpu()));
                TORCH_CHECK(torch::allclose(load.get_runtime(device).m_pressure, pressure * 2.));
                TORCH_CHECK(load.get_runtime().get_surfaces() == cpu_context.get_instance("first")
                                                                     .get_part_runtime()
                                                                     ->m_surfaces_runtimes.at("face"));
                TORCH_CHECK(load.get_runtime(device).get_surfaces() == snapshot->m_surfaces_runtimes.at("face"));
                load.set_parameters(target);
                load.build_runtimes(runtime);
            }
            const auto energy =
                load.get_runtime(device).get_potential_energy(runtime.gc_to_rgc(runtime.get_initial_gc()));
            const auto load_gradient = torch::autograd::grad({energy}, {pressure}, {}, true).front();
            TORCH_CHECK(torch::allclose(load_gradient, energy.to(pressure) / pressure));
            const auto gradient =
                torch::autograd::grad({runtime.get_instance("first").get_nodes().sum()}, {nodes}, {}, true)
                    .front();
            TORCH_CHECK(torch::allclose(gradient, torch::ones_like(nodes)));
            controller.get_assembly().build_runtimes({device});
            const auto &rebuilt = controller.get_assembly().get_runtime(device);
            TORCH_CHECK(rebuilt.get_device() == device);
            TORCH_CHECK(rebuilt.get_instance("first").get_part_runtime()->m_nodes.device() ==
                        device);
            TORCH_CHECK(snapshot->m_nodes.device() == device);
            TORCH_CHECK(rebuilt.get_instance("first").get_part_runtime()->m_surfaces_runtimes.at("face").front() !=
                        snapshot->m_surfaces_runtimes.at("face").front());
            if (device.is_cpu())
            {
                // Meta cannot evaluate the volume check. A failed job releases its partial trees.
                bool failed = false;
                try
                {
                    controller.get_assembly().build_runtimes({device, torch::kMeta});
                }
                catch (const c10::Error &)
                {
                    failed = true;
                }
                TORCH_CHECK(failed);
                for (const auto target : {torch::kCPU, torch::kMeta})
                {
                    TORCH_CHECK(missing_runtime(controller.get_assembly(), target));
                    TORCH_CHECK(missing_runtime(*part, target) && missing_runtime(*material, target));
                    TORCH_CHECK(missing_runtime(*part->get_definition().m_elements.at("tet"), target));
                    TORCH_CHECK(missing_runtime(controller.get_assembly().get_instance("first"), target));
                }
                controller.get_assembly().build_runtimes({device});
                TORCH_CHECK(&controller.get_assembly().get_runtime().get_part("part") == &part->get_runtime());
            }
        }
    }

    /// Verifies independent element geometry, numbering and material caches across instances and assembly
    /// runtimes.
    void check_instance_runtimes()
    {
        const auto nodes = torch::cat({torch::zeros({1, 3}, torch::kDouble), torch::eye(3, torch::kDouble)});
        const auto material = std::make_shared<torchfea::LinearElastic>(
            torchfea::LinearElasticDefinition{},
            torchfea::LinearElasticParameters(torch::tensor(10., torch::kDouble),
                                              torch::tensor(.25, torch::kDouble)));
        torchfea::PartDefinition mesh;
        mesh.m_elements.emplace("tet", std::make_shared<torchfea::C3D4>(
                                           torchfea::ElementDefinition({0}, {{0, 1, 2, 3}}, material)));
        const auto part = std::make_shared<torchfea::Part>(std::move(mesh), torchfea::PartParameters(nodes));
        torchfea::FEAController controller(make_instance_definition(part), {{"part", part}});
        auto *const runtime = &controller.get_assembly().get_runtime();
        const auto &first = runtime->get_instance("first");
        const auto &second = runtime->get_instance("second");
        TORCH_CHECK(&first.get_part() == part.get() && &second.get_part() == part.get());
        TORCH_CHECK(first.get_part_runtime() == second.get_part_runtime());
        TORCH_CHECK(first.get_part_runtime()->m_elements_runtimes.size() == 1);
        const auto reference_snapshot = part->get_shared_runtime();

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
        auto *const other = &other_controller.get_assembly().get_runtime();
        TORCH_CHECK(runtime->get_instance("first").get_part_runtime() == reference_snapshot);
        TORCH_CHECK(other->get_instance("first").get_part_runtime() != reference_snapshot);
        TORCH_CHECK(torch::allclose(runtime->assemble_rgc_force(coordinates), system.m_force));
        TORCH_CHECK(!torch::allclose(other->assemble_rgc_force(coordinates), system.m_force));
        controller.get_assembly().build_runtimes();
        const auto &rebuilt = controller.get_assembly().get_runtime();
        TORCH_CHECK(torch::allclose(rebuilt.assemble_rgc_force(coordinates),
                                    other->assemble_rgc_force(coordinates)));

        torchfea::AssemblyDefinition invalid_definition;
        invalid_definition.m_reference_points.emplace(
            "missing_position", std::pair{std::make_unique<torchfea::ReferencePointDefinition>(),
                                          std::unique_ptr<const torchfea::ReferencePointParameters>{}});
        const auto revision = rebuilt.get_revision();
        const auto accepted_force = rebuilt.assemble_rgc_force(coordinates);
        bool rejected = false;
        try
        {
            torchfea::Assembly invalid(std::move(invalid_definition));
        }
        catch (const c10::Error &)
        {
            rejected = true;
        }
        TORCH_CHECK(rejected && rebuilt.get_revision() == revision);
        TORCH_CHECK(torch::allclose(rebuilt.assemble_rgc_force(coordinates), accepted_force));
    }
} // namespace

/// Runs parameter ownership, autograd and component-runtime regression checks.
///
/// @return Zero after all checks succeed; failed checks raise a Torch exception.
int main()
{
    check_point_element_dispatch();
    check_definition_ownership();
    check_direct_part_lifetime();
    check_parameter_isolation();
    check_parameter_gradients();
    check_runtime_parameter_copies();
    check_standalone_runtimes();
    check_assembly_lifetime();
    check_runtime_devices();
    check_instance_runtimes();
    check_controller_lifetime();
}
