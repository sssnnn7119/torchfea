#include "assembly_fixture.h"
#include "assembly/assembly.h"
#include "assembly/boundarys/boundary_condition.h"
#include "assembly/loads/pressure.h"
#include "controller.h"
#include "part/elements/dimension3/c3d10.h"
#include "part/elements/dimension3/c3d15.h"
#include "part/elements/dimension3/c3d20.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/dimension3/c3d6.h"
#include "part/elements/dimension3/c3d8.h"
#include "part/elements/dimension3/surfaces/base_surface.h"
#include "part/elements/materials/linear_elastic.h"

#include <c10/util/Exception.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/cuda.h>

#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{
    class PointSpring;

    // Only the root may start a build. Prepared child snapshots expose computation and queries.
    template <class T, class... Args>
    concept PublicRuntimeBuild = requires(T &model, Args... args) { model.build_runtimes(args...); } ||
                                 requires(T &model, Args... args) { model.create_runtime(args...); };

    template <class T>
    concept PublicInitialization = requires(T &runtime) { runtime.initialize(); };

    static_assert(PublicRuntimeBuild<torchfea::Assembly>);
    static_assert(!PublicRuntimeBuild<torchfea::Part, torch::Device>);
    static_assert(!PublicRuntimeBuild<torchfea::Instance, std::weak_ptr<const torchfea::PartRuntime>>);
    static_assert(!PublicRuntimeBuild<torchfea::ReferencePoint, torch::Device>);
    static_assert(!PublicRuntimeBuild<torchfea::Pressure, torch::Device>);
    static_assert(!PublicRuntimeBuild<torchfea::BaseConstraint, torch::Device>);
    static_assert(!PublicRuntimeBuild<torchfea::BaseBoundary, torch::Device>);
    static_assert(!PublicRuntimeBuild<torchfea::C3D4, torch::Tensor>);
    static_assert(!PublicRuntimeBuild<torchfea::BaseSurface, torch::Tensor>);
    static_assert(!PublicRuntimeBuild<torchfea::LinearElastic, torch::Device>);
    static_assert(!PublicInitialization<torchfea::Runtime>);
    static_assert(!PublicInitialization<torchfea::ReferencePointRuntime>);
    static_assert(!PublicInitialization<torchfea::PressureRuntime>);
    static_assert(!std::is_constructible_v<torchfea::PartRuntime, const torchfea::Part &, torch::Device>);
    static_assert(!std::is_constructible_v<torchfea::C3D4Runtime,
                                           std::shared_ptr<const torchfea::Element3DDefinition>,
                                           const torch::Tensor &, const torchfea::SolidQuadrature &,
                                           std::shared_ptr<const torchfea::MaterialsBaseRuntime>>);

    static_assert(!std::is_copy_assignable_v<torchfea::AssemblyRuntime>);
    static_assert(std::is_same_v<decltype(std::declval<const torchfea::MaterialsBase &>().get_runtime()),
                                 const torchfea::MaterialsBaseRuntime &>);
    static_assert(!std::is_base_of_v<torchfea::ComponentRuntime, torchfea::MaterialsBaseRuntime>);
    static_assert(std::is_copy_constructible_v<torchfea::PartDefinition>);
    static_assert(std::is_copy_assignable_v<torchfea::PartDefinition>);
    // A moved std::map can allocate a new sentinel on MSVC. Tensor handles still move without copying.
    static_assert(std::is_move_constructible_v<torchfea::PartDefinition>);
    static_assert(std::is_nothrow_move_constructible_v<torchfea::PartParameters>);
    static_assert(std::is_nothrow_move_assignable_v<torchfea::PartDefinition>);
    static_assert(!std::is_constructible_v<torchfea::Part, torchfea::PartDefinition &&>);
    static_assert(!std::is_constructible_v<torchfea::C3D4, torchfea::ElementDefinition &&>);
    static_assert(!std::is_constructible_v<torchfea::LinearElastic, torchfea::LinearElasticDefinition &&>);
    static_assert(!std::is_copy_constructible_v<torchfea::Assembly>);
    static_assert(!std::is_move_constructible_v<torchfea::Assembly>);
    static_assert(!std::is_copy_assignable_v<torchfea::Assembly>);
    static_assert(!std::is_move_assignable_v<torchfea::Assembly>);
    static_assert(std::is_base_of_v<torchfea::ComponentRuntime, torchfea::EnergyProvider>);

    /// Checks whether a const model lookup reports a device slot as absent.
    ///
    /// @param[in] p_model Model or assembly whose registered runtime is queried.
    /// @param[in] p_device Previously requested calculation device.
    /// @return True if the device slot has been released.
    bool missing_runtime(const torchfea::Component &p_model, torch::Device p_device)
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

    /// The unit spring has no continuous inputs.
    struct PointSpringParameters final : torchfea::ElementParameters
    {
        using Model = PointSpring; ///< Model accepting these inputs.

        PointSpringParameters clone() const { return *this; }

        PointSpringParameters detached() const { return *this; }
    };


    /// Connectivity and factory for the custom single-node spring.
    struct PointSpringDefinition final : torchfea::ElementDefinition, std::enable_shared_from_this<PointSpringDefinition>
    {
        using Model = PointSpring; ///< Model created by this definition.

        PointSpringParameters m_parameters; ///< Initial spring inputs.

        using ElementDefinition::ElementDefinition;

        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<torchfea::BaseElement> create_component() const override;
    };

    /// Test-only point spring acting on a single displacement coordinate.
    class PointSpringRuntime final : public torchfea::BaseElementRuntime
    {
    public:
        using Model = PointSpring; ///< Model preparing this snapshot.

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
    class PointSpring final : public torchfea::BaseElement
    {
    public:
        using Model = PointSpring; ///< Concrete model.
        using Definition = PointSpringDefinition; ///< Persistent inputs.
        using Parameters = PointSpringParameters; ///< Working inputs.
        using Runtime = PointSpringRuntime; ///< Prepared snapshot.

        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definiition; }

        /// @return Independent working inputs retaining autograd history.
        Parameters get_parameters() const { return this->m_parameters.clone(); }

        /// @param[in] p_parameters Working inputs copied with their autograd history.
        void set_parameters(const torchfea::ComponentParameters &p_parameters) override
        {
            const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
            TORCH_CHECK(parameters, "Expected PointSpringParameters.");
            this->m_parameters = parameters->clone();
        }

        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable concrete snapshot.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override
        {
            return *this->m_runtimes.at(torchfea::resolve_device(p_device));
        }

        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only concrete snapshot.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override
        {
            return *this->m_runtimes.at(torchfea::resolve_device(p_device));
        }

        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const
        {
            return this->m_runtimes.at(torchfea::resolve_device(p_device));
        }

        /// Releases the prepared snapshots of this model.
        void clear_runtimes() override { this->m_runtimes.clear(); }

        PointSpring(const PointSpring &) = delete;

        PointSpring &operator=(const PointSpring &) = delete;

        /// A point spring has no boundary faces.
        std::span<const std::span<const int64_t>> get_surface_nodes() const override { return {}; }

    private:
        std::shared_ptr<const PointSpringDefinition> m_definiition; ///< Retained topology.
        PointSpringParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<PointSpringRuntime>> m_runtimes; ///< Snapshots by device.

        explicit PointSpring(std::shared_ptr<const PointSpringDefinition> p_definition) : m_definiition(std::move(p_definition)),
          m_parameters(this->m_definiition->m_parameters.detached()) {}

        /// Builds a spring on its part-local coordinate and links it into the device tree.
        std::shared_ptr<torchfea::BaseElementRuntime> create_runtime(
            const torch::Tensor &p_nodes) override
        {
            const auto index = 3 * this->get_definition().m_elems.at(0).at(0);
            auto runtime = std::make_shared<PointSpringRuntime>(p_nodes, index);
            this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
            return runtime;
        }

        friend struct PointSpringDefinition;
    };

    std::shared_ptr<torchfea::BaseElement> PointSpringDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<PointSpringDefinition>(*this);
        }
        return std::shared_ptr<PointSpring>(new PointSpring(std::move(definition)));
    }

    /// Verifies that PartRuntime dispatches a non-solid block to its own runtime constructor.
    void check_point_element_dispatch()
    {
        using namespace torchfea;
        PartDefinition definition{PartParameters(torch::zeros({2, 3}, torch::kDouble))};
        definition.m_elements_def.emplace(
            "spring", std::make_shared<PointSpringDefinition>(
                          std::vector<int64_t>{1}, std::vector<std::vector<int64_t>>{{1}}, nullptr));
        const auto assembly = test::mesh_assembly(std::move(definition));
        auto *const part = &assembly->get_part("part");
        auto &model = dynamic_cast<PointSpring &>(part->get_element("spring"));
        TORCH_CHECK(model.get_parent().lock().get() == part);
        model.set_parameters(model.get_parameters());
        bool rejected = false;
        try
        {
            static_cast<BaseElement &>(model).set_parameters(C3D4Parameters{});
        }
        catch (const c10::Error &)
        {
            rejected = true;
        }
        TORCH_CHECK(rejected);
        assembly->build_runtimes();
        const auto runtime = part->get_shared_runtime();
        const auto &spring = *runtime->m_elements_runtime.at("spring");
        TORCH_CHECK(spring.get_num_nodes_per_element() == 1);
        TORCH_CHECK(spring.get_potential_energy(torch::arange(6, torch::kDouble)).item<double>() == 4.5);
    }

    static_assert(std::is_same_v<torchfea::Pressure::Model, torchfea::Pressure>);
    static_assert(std::is_same_v<torchfea::PressureDefinition::Model, torchfea::Pressure>);
    static_assert(std::is_same_v<torchfea::PressureParameters::Model, torchfea::Pressure>);
    static_assert(std::is_same_v<torchfea::PressureRuntime::Model, torchfea::Pressure>);
    static_assert(std::is_base_of_v<torchfea::BaseLoad, torchfea::Pressure>);
    static_assert(std::is_base_of_v<torchfea::LoadDefinition, torchfea::PressureDefinition>);
    static_assert(std::is_base_of_v<torchfea::LoadParameters, torchfea::PressureParameters>);
    static_assert(std::is_base_of_v<torchfea::BaseLoadRuntime, torchfea::PressureRuntime>);

    static_assert(std::is_same_v<torchfea::C3D4::Definition, torchfea::C3D4Definition>);
    static_assert(std::is_same_v<torchfea::C3D4::Runtime, torchfea::C3D4Runtime>);
    static_assert(std::is_same_v<torchfea::C3D4::Parameters, torchfea::C3D4Parameters>);
    static_assert(std::is_same_v<torchfea::C3D4Definition::Model, torchfea::C3D4>);
    static_assert(std::is_same_v<decltype(std::declval<const torchfea::LoadDefinition &>().create_component()),
                                 std::shared_ptr<torchfea::BaseLoad>>);

    /// Verifies shared element ownership and definition transfer through the common component protocol.
    void check_definition_ownership()
    {
        using namespace torchfea;
        const auto nodes = torch::cat({torch::zeros({1, 3}, torch::kDouble), torch::eye(3, torch::kDouble)});
        const auto material = std::make_shared<LinearElasticDefinition>(
            LinearElasticParameters(torch::tensor(10.), torch::tensor(.25)));
        auto element = std::make_shared<C3D4Definition>(
            std::vector<int64_t>{1}, std::vector<std::vector<int64_t>>{{0, 1, 2, 3}}, material);
        PartDefinition definition{PartParameters(nodes)};
        definition.m_elements_def.emplace("tet", element);
        const auto &block_def = definition.m_elements_def.at("tet");
        const auto assembly = test::mesh_assembly(definition);
        const auto &block = dynamic_cast<const C3D4 &>(assembly->get_part("part").get_element("tet"));
        TORCH_CHECK(&block.get_definition() == block_def.get());
        assembly->build_runtimes();
        const auto original = block.get_shared_runtime();
        TORCH_CHECK(torch::equal(original->m_quadrature.m_weights, block.quadrature().m_weights));
        assembly->get_part("part").set_parameters(PartParameters(nodes * torch::tensor({2., 1., 1.})));
        assembly->build_runtimes();
        TORCH_CHECK(torch::allclose(block.get_runtime().get_weights(), 2. * original->get_weights()));
        static_assert(std::is_same_v<decltype(element->create_component()), std::shared_ptr<BaseElement>>);
        static_assert(std::is_same_v<decltype(block_def->create_component()), std::shared_ptr<BaseElement>>);
        const ElementDefinition &erased = *block_def;
        const auto from_base = erased.create_component();
        TORCH_CHECK(dynamic_cast<const C3D4 *>(from_base.get()) && &from_base->get_definition() == &erased);
        AssemblyDefinition tree;
        tree.m_parts_def.emplace("mesh", std::make_shared<PartDefinition>(definition));
        const auto model = tree.create_component();
        auto *const part = &model->get_part("mesh");
        const auto &part_element = dynamic_cast<const C3D4 &>(part->get_element("tet"));
        TORCH_CHECK(part_element.get_parent().expired() && part_element.get_material().get_parent().expired());
        model->bind_parents();
        TORCH_CHECK(part->get_parent().lock() == model);
        TORCH_CHECK(part_element.get_parent().lock().get() == part);
        TORCH_CHECK(part_element.get_material().get_parent().lock().get() == &part_element);
        auto copied_def = definition;
        TORCH_CHECK(copied_def.m_elements_def.at("tet") == element);
        TORCH_CHECK(element->m_material_def == material);
        copied_def.m_parameters.m_nodes.zero_();
        TORCH_CHECK(torch::equal(definition.m_parameters.m_nodes, nodes));
        TORCH_CHECK(&part->get_element("tet").get_definition() == definition.m_elements_def.at("tet").get());

        const Component &component = *part;
        static_assert(std::is_same_v<decltype(part->get_definition()), const PartDefinition &>);
        TORCH_CHECK(&component.get_definition() == &part->get_definition());
        part->set_parameters(PartParameters(nodes * 2));
        TORCH_CHECK(&dynamic_cast<C3D4 &>(part->get_element("tet")).get_material().get_definition() ==
                    definition.m_elements_def.at("tet")->m_material_def.get());
        TORCH_CHECK(torch::equal(part->get_nodes(), nodes * 2));
    }

    /// Compares shared edge numbering, selections and geometry gradients with Python's mixed-block conversion.
    void check_quadratic_interpolation()
    {
        using namespace torchfea;
        const auto nodes = torch::tensor({{0., 0., 0.}, {1., 0., 0.}, {1., 1., 0.}, {0., 1., 0.},
                                          {0., 0., 1.}, {1., 0., 1.}, {1., 1., 1.}, {0., 1., 1.}},
                                         torch::kDouble).requires_grad_(true);
        const auto material = std::make_shared<LinearElasticDefinition>(
            LinearElasticParameters(torch::tensor(10.), torch::tensor(.25)));
        PartDefinition mesh{PartParameters(nodes)};
        mesh.m_elements_def.emplace("tet", std::make_shared<C3D4Definition>(
            std::vector<int64_t>{5}, std::vector<std::vector<int64_t>>{{1, 3, 0, 5}}, material));
        mesh.m_elements_def.emplace("wedge", std::make_shared<C3D6Definition>(
            std::vector<int64_t>{7}, std::vector<std::vector<int64_t>>{{0, 1, 3, 4, 5, 7}}, material));
        mesh.m_elements_def.emplace("hex", std::make_shared<C3D8Definition>(
            std::vector<int64_t>{9}, std::vector<std::vector<int64_t>>{{0, 1, 2, 3, 4, 5, 6, 7}}, material));
        mesh.m_node_sets["base"] = {3, 2, 1, 0, 1};
        mesh.m_node_sets["corner"] = {1};
        mesh.m_surfaces["face"] = {{{5, 9}, 0}};
        TORCH_CHECK(mesh.m_order == 1 && mesh.create_component()->get_nodes().size(0) == 8);
        mesh.m_order = 3;
        AssemblyDefinition definition;
        definition.m_parts_def.emplace("mesh", std::make_shared<PartDefinition>(mesh));
        definition.m_instances_def.emplace("body", std::make_shared<InstanceDefinition>("mesh"));
        definition.m_boundaries_def.emplace("fixed", std::make_shared<BoundaryConditionDefinition>("body", "base"));
        FEAController controller(std::move(definition));
        auto &assembly = controller.initialize();
        const auto &prepared = assembly.get_runtime();
        TORCH_CHECK(prepared.get_instance("body").get_num_rgc_dofs() == 24 * 3);
        TORCH_CHECK(prepared.get_num_gc_dofs() == (24 - 9) * 3);
        TORCH_CHECK(prepared.get_num_rgc_dofs() == 24 * 3);
        auto *const part = &assembly.get_part("mesh");
        const auto first = part->get_shared_runtime();
        assembly.build_runtimes();
        const auto second = part->get_shared_runtime();
        TORCH_CHECK(first != second);
        TORCH_CHECK(first->m_elements_runtime.at("tet") != second->m_elements_runtime.at("tet"));
        TORCH_CHECK(first->get_surfaces("face").front() != second->get_surfaces("face").front());
        const auto &tet = dynamic_cast<const C3D10 &>(part->get_element("tet")).get_definition();
        const auto &wedge = dynamic_cast<const C3D15 &>(part->get_element("wedge")).get_definition();
        const auto &hex = dynamic_cast<const C3D20 &>(part->get_element("hex")).get_definition();
        TORCH_CHECK(tet.m_material_def == material && tet.m_element_labels.front() == 5);
        TORCH_CHECK(tet.m_elems.front() == std::vector<int64_t>({1, 3, 0, 5, 13, 9, 8, 14, 17, 11}));
        TORCH_CHECK(wedge.m_elems.front() == std::vector<int64_t>({0, 1, 3, 4, 5, 7, 8, 13, 9, 19, 22, 20, 10, 14, 18}));
        TORCH_CHECK(hex.m_elems.front() == std::vector<int64_t>(
            {0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 9, 19, 21, 23, 20, 10, 14, 16, 18}));
        TORCH_CHECK(mesh.m_elements_def.at("tet")->m_elems.front().size() == 4);
        TORCH_CHECK(part->get_parameters().m_nodes.size(0) == 8 && !part->get_nodes().requires_grad());
        part->set_parameters(PartParameters(nodes));
        assembly.build_runtimes();
        const auto runtime = part->get_shared_runtime();
        TORCH_CHECK(runtime->m_nodes.size(0) == 24 && torch::equal(runtime->m_nodes.slice(0, 0, 8), nodes));
        const auto &early_solid = dynamic_cast<const Element3DRuntime &>(*runtime->m_elements_runtime.at("tet"));
        const auto &early_face = *runtime->m_surfaces_runtime.at("face").front();
        auto active = torch::zeros({72}, torch::kBool);
        for (const auto &[name, element_runtime] : runtime->m_elements_runtime)
        {
            element_runtime->set_required_DoFs(active);
        }
        TORCH_CHECK(active.all().item<bool>());
        TORCH_CHECK(assembly.get_runtime().get_instance("body").get_num_rgc_dofs() == 72);
        TORCH_CHECK(early_solid.m_jacobian.defined() && early_face.m_jacobian.defined());
        TORCH_CHECK(torch::equal(runtime->m_nodes[8], (nodes[0] + nodes[1]) / 2));
        TORCH_CHECK(torch::equal(part->get_nodes(), nodes) && torch::equal(part->get_parameters().m_nodes, nodes));
        TORCH_CHECK(runtime->m_node_sets.at("base") == std::vector<int64_t>({0, 1, 2, 3, 8, 9, 12, 13, 15}));
        TORCH_CHECK(runtime->m_node_sets.at("corner") == std::vector<int64_t>({1}));
        TORCH_CHECK(part->get_runtime().get_surfaces("face").size() == 2);
        const auto gradient = torch::autograd::grad({runtime->m_nodes.sum()}, {nodes}).front();
        const auto expected = torch::tensor({3., 3., 2.5, 3.5, 2.5, 4., 2.5, 3.}, torch::kDouble);
        TORCH_CHECK(torch::equal(gradient, expected.unsqueeze(1).expand_as(nodes)));
        part->set_parameters(PartParameters(nodes * 2.));
        assembly.build_runtimes();
        TORCH_CHECK(torch::equal(part->get_runtime().m_nodes, runtime->m_nodes * 2.));

        // An adjacent linear block must use the midside nodes supplied by a quadratic block.
        PartDefinition mixed{PartParameters(runtime->m_nodes), 2};
        mixed.m_elements_def.emplace("hex", std::make_shared<C3D20Definition>(hex));
        mixed.m_elements_def.emplace("tet", mesh.m_elements_def.at("tet"));
        const auto joined_assembly = test::mesh_assembly(std::move(mixed));
        joined_assembly->build_runtimes();
        const auto *joined = &joined_assembly->get_part("part");
        TORCH_CHECK(joined->get_runtime().m_nodes.size(0) == 27);
        TORCH_CHECK(joined->get_element("tet").get_definition().m_elems.front().at(6) == 8);
    }

    /// Checks stable definition identity throughout the controller-owned model.
    void check_direct_part_lifetime()
    {
        using namespace torchfea;
        AssemblyDefinition definition;
        definition.m_parts_def.try_emplace("part", std::make_shared<torchfea::PartDefinition>(
                                                       PartParameters(torch::zeros({1, 3}, torch::kDouble))));
        const auto placement = std::make_shared<InstanceDefinition>("part");
        definition.m_instances_def.emplace("instance", placement);
        definition.m_instances_def.emplace("other", placement);
        FEAController controller(definition);
        auto &assembly = controller.build_assembly();
        const auto &root = assembly.get_definition();
        TORCH_CHECK(&root != &definition);
        TORCH_CHECK(root.m_parts_def.at("part").get() == &assembly.get_part("part").get_definition());
        TORCH_CHECK(root.m_instances_def.at("instance").get() == &assembly.get_instance("instance").get_definition());
        TORCH_CHECK(&assembly.get_part("part") == &assembly.get_instance("instance").get_part());
        assembly.build_runtimes();
        const auto &tree = assembly.get_runtime();
        TORCH_CHECK(&tree.get_part("part") == tree.get_instance("instance").get_part_runtime().get());
        TORCH_CHECK(&assembly.get_instance("other").get_definition() == placement.get());
        TORCH_CHECK(tree.get_instance("instance").get_rgc_slice().first == 0 &&
                    tree.get_instance("other").get_rgc_slice().first == 3);
    }

    /// Checks parent traversal and definition lifetimes as successive owners are released.
    void check_model_parents()
    {
        using namespace torchfea;
        std::shared_ptr<const Assembly> assembly;
        std::shared_ptr<const Part> part;
        std::shared_ptr<const BaseElement> element;
        std::shared_ptr<const MaterialsBase> material_model;
        std::shared_ptr<const Instance> instance_model;
        {
            auto mesh = std::make_shared<PartDefinition>(PartParameters(torch::eye(3)));
            auto material = std::make_shared<LinearElasticDefinition>(
                LinearElasticParameters(torch::tensor(10.), torch::tensor(.25)));
            mesh->m_elements_def.emplace("solid", std::make_shared<C3D4Definition>(
                std::vector<int64_t>{}, std::vector<std::vector<int64_t>>{}, std::move(material)));
            AssemblyDefinition definition;
            definition.m_parts_def.emplace("mesh", std::move(mesh));
            definition.m_instances_def.emplace("copy", std::make_shared<InstanceDefinition>("mesh"));
            FEAController controller(std::move(definition));
            controller.build_assembly();
            const auto &mesh_model = controller.get_assembly().get_part("mesh");
            const auto &solid = dynamic_cast<const C3D4 &>(mesh_model.get_element("solid"));
            material_model = solid.get_material().shared_from_this();
            instance_model = controller.get_assembly().get_instance("copy").shared_from_this();
            element = solid.get_material().get_parent().lock();
            TORCH_CHECK(element.get() == &solid);
            part = element->get_parent().lock();
            TORCH_CHECK(part.get() == &mesh_model);
            assembly = part->get_parent().lock();
            TORCH_CHECK(assembly.get() == &controller.get_assembly() && assembly->get_parent().expired());
        }
        TORCH_CHECK(dynamic_cast<const Assembly &>(*assembly).get_definition().m_parts_def.contains("mesh"));
        assembly.reset();
        TORCH_CHECK(part->get_parent().expired());
        TORCH_CHECK(instance_model->get_parent().expired());
        TORCH_CHECK(dynamic_cast<const InstanceDefinition &>(instance_model->get_definition()).m_part_name == "mesh");
        TORCH_CHECK(&dynamic_cast<const Part &>(*part).get_element("solid") == element.get());
        part.reset();
        TORCH_CHECK(element->get_parent().expired());
        const auto &solid = dynamic_cast<const C3D4 &>(*element);
        TORCH_CHECK(solid.get_material().get_parent().lock() == element);
        TORCH_CHECK(solid.get_definition().m_material_def.get() == &solid.get_material().get_definition());
        element.reset();
        TORCH_CHECK(material_model->get_parent().expired());
        const auto &law = dynamic_cast<const LinearElastic &>(*material_model);
        TORCH_CHECK(law.get_definition().m_parameters.m_E.item<double>() == 10.);
    }

    /// Verifies isolation of constructor inputs, setter inputs and queried parameter fields.
    void check_parameter_isolation()
    {
        auto nodes = torch::zeros({4, 3}, torch::kDouble);
        torchfea::PartParameters parameters(nodes);
        nodes.fill_(1.);
        TORCH_CHECK(parameters.m_nodes.eq(0.).all().item<bool>());

        torchfea::PartDefinition source(parameters);
        source.m_node_sets.emplace("base", std::vector<int64_t>{0, 1});
        const auto storage = source.m_parameters.m_nodes.const_data_ptr();
        const torchfea::PartDefinition part_def(std::move(source));
        TORCH_CHECK(part_def.m_parameters.m_nodes.const_data_ptr() == storage);
        TORCH_CHECK(part_def.m_node_sets.at("base") == std::vector<int64_t>({0, 1}));
        const auto part = part_def.create_component();
        TORCH_CHECK(part);
        TORCH_CHECK(&part->get_definition() != &part_def);
        const auto from_temporary = torchfea::PartDefinition(parameters).create_component();
        TORCH_CHECK(from_temporary);
        TORCH_CHECK(torch::equal(from_temporary->get_definition().m_parameters.m_nodes, parameters.m_nodes));
        parameters.m_nodes.fill_(2.);
        TORCH_CHECK(part->get_parameters().m_nodes.eq(0.).all().item<bool>());
        auto queried = part->get_parameters();
        queried.m_nodes.fill_(3.);
        TORCH_CHECK(part->get_parameters().m_nodes.eq(0.).all().item<bool>());

        part->set_parameters(parameters);
        parameters.m_nodes.fill_(4.);
        TORCH_CHECK(part->get_parameters().m_nodes.eq(2.).all().item<bool>());
    }

    /// Verifies gradients through all material fields after constructor and setter copies.
    void check_parameter_gradients()
    {
        const auto young_modulus = torch::tensor(10., torch::kDouble).requires_grad_(true);
        const auto poisson_ratio = torch::tensor(.25, torch::kDouble).requires_grad_(true);
        const torchfea::LinearElasticDefinition material_def{
            torchfea::LinearElasticParameters(young_modulus, poisson_ratio)};
        const auto assembly = torchfea::test::mesh_assembly(
            torchfea::test::material_mesh(std::make_shared<torchfea::LinearElasticDefinition>(material_def)));
        auto &element = dynamic_cast<torchfea::C3D4 &>(assembly->get_part("part").get_element("block"));
        auto *const material = &dynamic_cast<torchfea::LinearElastic &>(element.get_material());
        TORCH_CHECK(!material->get_parameters().m_E.requires_grad() &&
                    !material->get_parameters().m_nu.requires_grad());
        TORCH_CHECK(material_def.m_parameters.m_E.data_ptr() != material->get_parameters().m_E.data_ptr());
        material->set_parameters(material_def.m_parameters);
        assembly->build_runtimes();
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
        assembly->build_runtimes();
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
        const auto material = std::make_shared<LinearElasticDefinition>(
            LinearElasticParameters(torch::tensor(10., torch::kDouble), torch::tensor(.25, torch::kDouble)));
        PartDefinition mesh{torchfea::PartParameters(nodes)};
        mesh.m_elements_def.emplace(
            "tet", std::make_shared<C3D4Definition>(
                       std::vector<int64_t>{0}, std::vector<std::vector<int64_t>>{{0, 1, 2, 3}}, material));
        mesh.m_surfaces.emplace("closed", std::vector<std::pair<std::vector<int64_t>, int64_t>>{
                                              {{0}, 0}, {{0}, 1}, {{0}, 2}, {{0}, 3}});
        AssemblyDefinition definition;
        definition.m_parts_def.emplace("part", std::make_shared<torchfea::PartDefinition>(std::move(mesh)));
        definition.m_instances_def.emplace(
            "instance", std::make_shared<torchfea::InstanceDefinition>("part", InstanceParameters()));
        const auto position = torch::tensor({.1, .2, .3}, torch::kDouble).requires_grad_(true);
        definition.m_reference_points_def.emplace("point", std::make_shared<ReferencePointDefinition>(
            ReferencePointParameters(position)));
        definition.m_loads_def.emplace("pressure", std::make_shared<PressureDefinition>("instance", "closed"));
        const auto assembly = definition.create_component();
        assembly->bind_parents();
        auto *const pressure = &dynamic_cast<Pressure &>(assembly->get_load("pressure"));
        pressure->set_parameters(PressureParameters(torch::tensor(.7, torch::kDouble)));
        assembly->build_runtimes();
        const auto &runtime = assembly->get_runtime();
        const auto coordinates = runtime.gc_to_rgc(runtime.get_initial_gc());
        BaseLoad &load_model = *pressure;
        const auto initial_energy = std::as_const(load_model).get_runtime().get_potential_energy(coordinates);
        const auto initial_response = pressure->get_runtime().get_force_and_tangent(coordinates);
        AssemblyRuntime copy(runtime);
        auto &direct = dynamic_cast<PressureRuntime &>(copy.get_load("pressure"));
        TORCH_CHECK(torch::allclose(direct.get_potential_energy(coordinates), initial_energy));
        const auto surface = direct.get_surfaces().front();
        direct.set_work_condition(PressureParameters(torch::tensor(1.4, torch::kDouble)));
        TORCH_CHECK(direct.get_surfaces().front() == surface);
        TORCH_CHECK(torch::allclose(direct.get_potential_energy(coordinates), initial_energy * 2.));
        pressure->set_parameters(PressureParameters(torch::tensor(1.4, torch::kDouble)));
        TORCH_CHECK(
            torch::allclose(pressure->get_runtime().get_potential_energy(coordinates), initial_energy));
        assembly->build_runtimes();
        TORCH_CHECK(
            torch::allclose(pressure->get_runtime().get_potential_energy(coordinates), initial_energy * 2.));

        const auto magnitude = torch::tensor(2.1, torch::kDouble).requires_grad_(true);
        PressureParameters target(magnitude);
        BaseLoadRuntime &load = load_model.get_runtime();
        load.set_work_condition(target);
        {
            const torch::NoGradGuard guard;
            target.m_pressure.zero_();
        }
        const auto current = load.get_parameter_values();
        TORCH_CHECK(current.dim() == 1 && current.numel() == 1 && torch::equal(current[0], magnitude));
        TORCH_CHECK(torch::autograd::grad({current.sum()}, {magnitude}, {}, true).front().item<double>() == 1.);
        const auto applied_energy = pressure->get_runtime().get_potential_energy(coordinates);
        const auto applied_response = pressure->get_runtime().get_force_and_tangent(coordinates);
        TORCH_CHECK(torch::allclose(applied_energy, initial_energy * 3.));
        TORCH_CHECK(pressure->get_parameters().m_pressure.item<double>() == 1.4);
        TORCH_CHECK(
            torch::allclose(applied_response.m_force.m_values, initial_response.m_force.m_values * 3.));
        TORCH_CHECK(torch::allclose(applied_response.m_values, initial_response.m_values * 3.));
        const auto gradient = torch::autograd::grad({applied_energy}, {magnitude}).front();
        TORCH_CHECK(torch::allclose(gradient, applied_energy / magnitude, 1e-12, 1e-12));

        auto *const point = &assembly->get_reference_point("point");
        point->set_parameters(ReferencePointParameters(position * 2.));
        TORCH_CHECK(torch::allclose(point->get_runtime().get_node(), position));
        assembly->build_runtimes();
        {
            const torch::NoGradGuard guard;
            auto queried = point->get_runtime().get_node();
            queried.zero_();
        }
        TORCH_CHECK(torch::allclose(point->get_runtime().get_node(), position * 2.));
        const auto position_gradient =
            torch::autograd::grad({point->get_runtime().get_node().sum()}, {position}).front();
        TORCH_CHECK(torch::allclose(position_gradient, torch::full_like(position, 2.)));

        // A complete worker still owns its part tree after the original assembly is released.
        assembly->build_runtimes();
        const auto instance = assembly->get_instance("instance").get_shared_runtime();
        const auto old_load = pressure->get_shared_runtime();
        const std::weak_ptr<const AssemblyRuntime> owner = assembly->get_shared_runtime();
        const std::weak_ptr<const PartRuntime> part_link = instance->get_part_runtime();
        const std::weak_ptr<const SurfaceRuntime> face_link = part_link.lock()->get_surfaces("closed").front();
        {
            AssemblyRuntime worker(assembly->get_runtime());
            assembly->clear_runtimes();
            TORCH_CHECK(owner.expired() && !part_link.expired() && !face_link.expired());
            TORCH_CHECK(worker.get_instance("instance").get_nodes().size(0) == 4);
            TORCH_CHECK(old_load->get_potential_energy(coordinates).defined());
        }
        TORCH_CHECK(part_link.expired() && face_link.expired());
        bool expired_part = false;
        try
        {
            (void)instance->get_nodes();
        }
        catch (const c10::Error &)
        {
            expired_part = true;
        }
        TORCH_CHECK(expired_part);
        bool expired_surface = false;
        try
        {
            (void)old_load->get_potential_energy(coordinates);
        }
        catch (const c10::Error &)
        {
            expired_surface = true;
        }
        TORCH_CHECK(expired_surface);
    }

    /// Verifies retained element and material calculations after their source models are destroyed.
    void check_retained_runtimes()
    {
        using namespace torchfea;
        const auto modulus = torch::tensor(10., torch::kDouble).requires_grad_(true);
        const auto nodes = torch::cat({torch::zeros({1, 3}, torch::kDouble), torch::eye(3, torch::kDouble)});
        std::shared_ptr<const C3D4Runtime> runtime;
        {
            const auto material = std::make_shared<LinearElasticDefinition>(
                LinearElasticParameters(modulus, torch::tensor(.25, torch::kDouble)));
            const C3D4Definition element_def({0}, {{0, 1, 2, 3}}, material);
            const auto assembly = test::mesh_assembly(
                test::solid_mesh(nodes, std::make_shared<C3D4Definition>(element_def)));
            auto &element = dynamic_cast<C3D4 &>(assembly->get_part("part").get_element("block"));
            element.get_material().set_parameters(material->m_parameters);
            assembly->build_runtimes();
            runtime = element.get_shared_runtime();
        }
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
        AssemblyDefinition definition;
        definition.m_parts_def.try_emplace("part", std::make_shared<torchfea::PartDefinition>(
                                                       PartParameters(torch::zeros({1, 3}, torch::kDouble))));
        definition.m_instances_def.try_emplace("instance",
                                               std::make_shared<torchfea::InstanceDefinition>("part"));
        {
            const auto assembly = definition.create_component();
            TORCH_CHECK(assembly);
            assembly->bind_parents();
            const auto *expected = &assembly->get_part("part");
            bool missing = false;
            try
            {
                (void)assembly->get_runtime();
            }
            catch (const std::out_of_range &)
            {
                missing = true;
            }
            TORCH_CHECK(missing && missing_runtime(*assembly, torch::kCPU) && missing_runtime(*expected, torch::kCPU));
            assembly->build_runtimes({torch::kCPU, torch::Device("cpu:0")});
            const auto initial_revision = assembly->get_runtime().get_revision();
            TORCH_CHECK(initial_revision == 0);
            assembly->build_runtimes();
            const auto &runtime = assembly->get_runtime();
            TORCH_CHECK(runtime.get_revision() == initial_revision + 1);
            TORCH_CHECK(runtime.get_instance("instance").get_part_runtime() == expected->get_shared_runtime());
            TORCH_CHECK(runtime.get_instance("instance").get_num_rgc_dofs() == 3);
            TORCH_CHECK(&std::as_const(*assembly).get_runtime() == &runtime);

            StaticImplicitSolver solver;
            solver.add_step({"root", {}});
            TORCH_CHECK(solver.solve(*assembly).front().m_converged);

            const auto &solved = assembly->get_runtime();
            const auto solved_revision = solved.get_revision();
            TORCH_CHECK(solved.get_instance("instance").get_part_runtime() == expected->get_shared_runtime());
            assembly->build_runtimes();
            const auto &rebuilt = assembly->get_runtime();
            TORCH_CHECK(rebuilt.get_revision() == solved_revision + 1);
            TORCH_CHECK(rebuilt.gc_to_rgc(rebuilt.get_initial_gc()).numel() == 3);

            // The prepared mesh determines numbering. A retained snapshot keeps its old layout.
            const auto previous = assembly->get_shared_runtime();
            assembly->get_part("part").set_parameters(PartParameters(torch::zeros({2, 3}, torch::kDouble)));
            assembly->build_runtimes();
            const auto &resized = assembly->get_runtime();
            TORCH_CHECK(resized.get_instance("instance").get_num_rgc_dofs() == 6);
            TORCH_CHECK(resized.get_rgc_slice("instance") == std::make_pair(int64_t{0}, int64_t{6}));
            TORCH_CHECK(assembly->get_instance("instance").get_runtime().get_rgc_slice() == resized.get_rgc_slice("instance"));
            TORCH_CHECK(resized.get_rgc().numel() == 6);
            TORCH_CHECK(previous->get_rgc_slice("instance") == std::make_pair(int64_t{0}, int64_t{3}));
            TORCH_CHECK(previous->get_rgc().numel() == 3);
        }
    }

    /// Verifies solver and model ownership, runtime rebuilds and source-input lifetime.
    void check_controller_lifetime()
    {
        {
            torchfea::AssemblyDefinition definition;
            definition.m_parts_def.try_emplace(
                "part", std::make_shared<torchfea::PartDefinition>(
                            torchfea::PartParameters(torch::zeros({1, 3}, torch::kDouble))));
            torchfea::FEAController controller(std::move(definition));
            TORCH_CHECK(!controller.has_assembly());
            const auto initial_model = controller.build_assembly().shared_from_this();
            const auto *expected = &controller.get_assembly().get_part("part");
            controller.get_assembly().build_runtimes();
            auto &runtime = controller.get_assembly().get_runtime();
            TORCH_CHECK(&controller.get_assembly().get_part("part") == expected);
            TORCH_CHECK(&std::as_const(controller).get_assembly().get_part("part") == expected);
            TORCH_CHECK(&controller.get_assembly().get_runtime() == &runtime);
            TORCH_CHECK(&std::as_const(controller).get_assembly().get_runtime() == &runtime);
            const auto revision = runtime.get_revision();
            controller.get_assembly().build_runtimes();
            const auto &rebuilt = controller.get_assembly().get_runtime();
            TORCH_CHECK(rebuilt.get_revision() == revision + 1);
            TORCH_CHECK(std::as_const(controller).get_assembly().get_definition().m_instances_def.empty());
            TORCH_CHECK(&controller.get_assembly().get_part("part") == expected);
            controller.get_solver().add_step({"root", {}});
            const auto gc0 = rebuilt.get_initial_gc();
            const auto nodes = torch::ones({1, 3}, torch::kDouble);
            auto edited = std::make_shared<torchfea::PartDefinition>(*controller.get_definition().m_parts_def.at("part"));
            edited->m_parameters = torchfea::PartParameters(nodes);
            controller.get_definition().m_parts_def.at("part") = edited;
            const auto &prepared = controller.initialize();
            TORCH_CHECK(&prepared == &controller.get_assembly());
            TORCH_CHECK(&controller.get_assembly() != initial_model.get());
            TORCH_CHECK(&controller.get_assembly().get_part("part") != expected);
            TORCH_CHECK(controller.get_assembly().get_part("part").get_parent().lock().get() == &controller.get_assembly());
            const auto &initialized = prepared.get_runtime();
            TORCH_CHECK(initialized.get_revision() == 0);
            TORCH_CHECK(torch::equal(initialized.get_part("part").m_nodes, nodes));
            TORCH_CHECK(controller.get_solver().get_results().empty());
            const auto prepared_model = prepared.weak_from_this();
            const auto states = controller.solve(gc0);
            TORCH_CHECK(prepared_model.expired());
            TORCH_CHECK(std::as_const(controller).get_assembly().get_runtime().get_revision() == 0);
            TORCH_CHECK(states.size() == 1 && states.front().m_converged);
            TORCH_CHECK(std::as_const(controller).get_solver().get_result("root").m_gc.defined());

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
            torchfea::StaticOptions options;
            options.m_worker_devices = {torch::kCPU, torch::Device("cpu:0")};
            other_controller.set_solver(std::make_unique<torchfea::StaticImplicitSolver>(options));
            const auto &other_prepared = other_controller.initialize();
            TORCH_CHECK(other_prepared.get_runtime().get_revision() == 0);
            const auto first_model = other_prepared.weak_from_this();
            other_controller.get_solver().add_step({"independent", {}});
            TORCH_CHECK(other_controller.solve().front().m_converged);
            TORCH_CHECK(first_model.expired());
            TORCH_CHECK(other_controller.get_assembly().get_runtime().get_revision() == 0);
            TORCH_CHECK(&other_controller.get_assembly().get_runtime() != &controller.get_assembly().get_runtime());
            TORCH_CHECK(controller.get_solver().get_result("root").m_gc.defined());
        }
    }

    /// Creates two placements of one shared part for independent cache verification.
    ///
    /// @param[in] p_part Shared source mesh directly referenced by both placements.
    /// @return Fresh assembly inputs with separate identity and rotated placements.
    torchfea::AssemblyDefinition make_instance_definition(const torchfea::PartDefinition &p_part)
    {
        torchfea::AssemblyDefinition definition;
        definition.m_parts_def.emplace("part", std::make_shared<torchfea::PartDefinition>(p_part));
        definition.m_instances_def.emplace(
            "first", std::make_shared<torchfea::InstanceDefinition>("part", torchfea::InstanceParameters()));
        definition.m_instances_def.emplace(
            "second", std::make_shared<torchfea::InstanceDefinition>(
                          "part", torchfea::InstanceParameters(torch::tensor({2., 0., 0.}, torch::kDouble),
                                                               torch::tensor({0., 0., .2}, torch::kDouble))));
        return definition;
    }

    /// Verifies CPU model inputs and consistently placed runtime copies preserve their gradients.
    void check_runtime_devices()
    {
        using namespace torchfea;
        const auto slots = test::mesh_assembly(test::material_mesh(std::make_shared<LinearElasticDefinition>(
            LinearElasticParameters(torch::tensor(10.), torch::tensor(.25)))));
        auto &block = dynamic_cast<C3D4 &>(slots->get_part("part").get_element("block"));
        auto &elastic_slots = dynamic_cast<LinearElastic &>(block.get_material());
        slots->build_runtimes();
        const auto cpu_slot = elastic_slots.get_shared_runtime();
        elastic_slots.set_parameters(LinearElasticParameters(torch::tensor({20., 30.}), torch::tensor(.25)));
        slots->build_runtimes();
        TORCH_CHECK(cpu_slot->m_E.numel() == 1 && cpu_slot->get_device().is_cpu());
        TORCH_CHECK(elastic_slots.get_runtime().m_E[1].item<double>() == 30.);

        AssemblyDefinition context_def;
        context_def.m_parts_def.try_emplace("part", std::make_shared<torchfea::PartDefinition>(
                                                        PartParameters(torch::zeros({1, 3}, torch::kDouble))));
        const auto contexts = context_def.create_component();
        TORCH_CHECK(contexts);
        contexts->bind_parents();
        auto *const source = &contexts->get_part("part");
        contexts->build_runtimes({torch::kCPU, torch::Device("cpu:0"), torch::kMeta});
        std::weak_ptr<const PartRuntime> old_cpu = source->get_shared_runtime();
        std::weak_ptr<const PartRuntime> old_meta = source->get_shared_runtime(torch::kMeta);
        StaticImplicitSolver cpu_solver;
        cpu_solver.add_step({"root", {}});
        TORCH_CHECK(cpu_solver.solve(*contexts).front().m_converged);
        TORCH_CHECK(old_cpu.expired() && old_meta.expired());
        TORCH_CHECK(missing_runtime(*contexts, torch::kMeta) && missing_runtime(*source, torch::kMeta));
        TORCH_CHECK(contexts->get_runtime().get_device().is_cpu());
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
            const auto material_def =
                std::make_shared<LinearElasticDefinition>(LinearElasticParameters(modulus, poisson_ratio));
            PartDefinition definition{PartParameters(nodes)};
            definition.m_elements_def.emplace(
                "tet",
                std::make_shared<C3D4Definition>(
                    std::vector<int64_t>{0}, std::vector<std::vector<int64_t>>{{0, 1, 2, 3}}, material_def));
            definition.m_surfaces.emplace("face",
                                          std::vector<std::pair<std::vector<int64_t>, int64_t>>{{{0}, 2}});
            definition.m_node_sets["origin"] = {0};
            auto inputs = make_instance_definition(definition);
            inputs.m_reference_points_def.emplace("point", std::make_shared<ReferencePointDefinition>(
                ReferencePointParameters(nodes[0])));
            inputs.m_loads_def.emplace("load", std::make_shared<PressureDefinition>("first", "face"));
            inputs.m_boundaries_def.emplace("fixed", std::make_shared<BoundaryConditionDefinition>(
                "first", "origin", std::vector<int64_t>{0}));
            FEAController controller(std::move(inputs));
            auto *part = &controller.build_assembly().get_part("part");
            auto *material =
                &dynamic_cast<LinearElastic &>(dynamic_cast<C3D4 &>(part->get_element("tet")).get_material());
            TORCH_CHECK(!part->get_nodes().requires_grad());
            part->set_parameters(PartParameters(nodes));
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
            auto *const load = &dynamic_cast<Pressure &>(controller.get_assembly().get_load("load"));
            load->set_parameters(target);
            controller.get_assembly().build_runtimes({requested, torch::kCPU});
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
            const auto solid =
                std::dynamic_pointer_cast<const C3D4Runtime>(snapshot->m_elements_runtime.at("tet"));
            TORCH_CHECK(solid && solid->get_device() == device && solid->m_quadrature.m_derivatives.device() == device);
            TORCH_CHECK(solid->m_quadrature.m_weights.device() == device);
            TORCH_CHECK(solid->m_jacobian.device() == device && solid->m_gradients.device() == device);
            const auto elastic = std::dynamic_pointer_cast<const LinearElasticRuntime>(solid->m_material_runtime);
            TORCH_CHECK(&runtime.get_part("part") == snapshot.get());
            TORCH_CHECK(&controller.get_assembly().get_instance("first").get_runtime(device) == &runtime.get_instance("first"));
            TORCH_CHECK(&part->get_element("tet").get_runtime(device) == solid.get());
            TORCH_CHECK(&material->get_runtime(device) == elastic.get());
            TORCH_CHECK(elastic && elastic->get_device() == device && elastic->m_E.device() == device && elastic->m_nu.device() == device);
            const auto &surface = *snapshot->m_surfaces_runtime.at("face").front();
            TORCH_CHECK(surface.get_device() == device && surface.m_nodes.device() == device && surface.m_shape.device() == device);
            TORCH_CHECK(surface.m_weights.device() == device && surface.m_indices.device() == device);
            TORCH_CHECK(load->get_shared_runtime(requested).get() == &runtime.get_load("load"));
            const auto &reference = controller.get_assembly().get_reference_point("point");
            TORCH_CHECK(reference.get_shared_runtime(requested).get() == &runtime.get_reference_point("point"));
            const auto *fixed = &runtime.get_boundary("fixed");
            TORCH_CHECK(fixed->get_device() == device &&
                        &controller.get_assembly().get_boundary("fixed").get_runtime(requested) == fixed);
            TORCH_CHECK(fixed->get_output_dofs().device().is_cpu());
            auto mask = torch::ones({static_cast<int64_t>(runtime.get_num_rgc_dofs())}, torch::kBool);
            fixed->set_required_DoFs(mask);
            TORCH_CHECK(!mask[0].item<bool>() && mask.slice(0, 1).all().item<bool>());
            TORCH_CHECK(load->get_parameters().m_pressure.device().is_cpu());
            TORCH_CHECK(load->get_runtime(device).get_device() == device &&
                        load->get_runtime(device).get_parameter_values().device() == device);
            if (requested.is_cuda())
            {
                auto &cpu_context = controller.get_assembly().get_runtime(torch::kCPU);
                load->get_runtime(device).set_work_condition(PressureParameters(pressure * 2.));
                TORCH_CHECK(torch::allclose(load->get_runtime().get_parameter_values()[0], pressure.cpu()));
                TORCH_CHECK(torch::allclose(load->get_runtime(device).get_parameter_values()[0], pressure * 2.));
                TORCH_CHECK(load->get_runtime().get_surfaces() == cpu_context.get_instance("first")
                                                                     .get_part_runtime()
                                                                     ->get_surfaces("face"));
                TORCH_CHECK(load->get_runtime(device).get_surfaces() == snapshot->get_surfaces("face"));
                load->get_runtime(device).set_work_condition(target);
            }
            const auto energy =
                load->get_runtime(device).get_potential_energy(runtime.gc_to_rgc(runtime.get_initial_gc()));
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
            TORCH_CHECK(rebuilt.get_instance("first").get_part_runtime()->m_surfaces_runtime.at("face").front() !=
                        snapshot->m_surfaces_runtime.at("face").front());
            if (device.is_cpu())
            {
                // Meta cannot evaluate the solid's volume check after preparing its material.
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
                const auto &cpu = std::as_const(controller.get_assembly()).get_runtime(device);
                TORCH_CHECK(cpu.get_instance("first").get_part_runtime() == part->get_shared_runtime(device));
                TORCH_CHECK(torch::allclose(cpu.get_instance("first").get_nodes(), nodes));
                TORCH_CHECK(material->get_runtime(torch::kMeta).m_E.is_meta());
                // Numbering finished before the element geometry failed on Meta.
                const auto partial = part->get_shared_runtime(torch::kMeta);
                const auto &first = controller.get_assembly().get_instance("first").get_runtime(torch::kMeta);
                const auto &block = dynamic_cast<const Element3DRuntime &>(*partial->m_elements_runtime.at("tet"));
                TORCH_CHECK(partial->m_nodes.is_meta() && !block.m_jacobian.defined());
                TORCH_CHECK(&part->get_element("tet").get_runtime(torch::kMeta) == &block);
                TORCH_CHECK(first.get_part_runtime() == partial);
                TORCH_CHECK(first.get_rgc_slice() == cpu.get_rgc_slice("first"));
                TORCH_CHECK(!first.m_rotation_matrix.defined());
                TORCH_CHECK(missing_runtime(controller.get_assembly(), torch::kMeta));
                controller.get_assembly().build_runtimes({device});
                TORCH_CHECK(&controller.get_assembly().get_runtime().get_part("part") == &part->get_runtime());
                TORCH_CHECK(missing_runtime(*material, torch::kMeta));
            }
        }
    }

    /// Verifies independent element geometry, numbering and material caches across instances and assembly
    /// runtimes.
    void check_instance_runtimes()
    {
        const auto nodes = torch::cat({torch::zeros({1, 3}, torch::kDouble), torch::eye(3, torch::kDouble)});
        const auto material_def =
            std::make_shared<torchfea::LinearElasticDefinition>(torchfea::LinearElasticParameters(
                torch::tensor(10., torch::kDouble), torch::tensor(.25, torch::kDouble)));
        torchfea::PartDefinition mesh{torchfea::PartParameters(nodes)};
        mesh.m_elements_def.emplace(
            "tet", std::make_shared<torchfea::C3D4Definition>(
                       std::vector<int64_t>{0}, std::vector<std::vector<int64_t>>{{0, 1, 2, 3}}, material_def));
        torchfea::FEAController controller(make_instance_definition(mesh));
        auto *part = &controller.build_assembly().get_part("part");
        auto &material = dynamic_cast<torchfea::C3D4 &>(part->get_element("tet")).get_material();
        controller.get_assembly().build_runtimes();
        auto *const runtime = &controller.get_assembly().get_runtime();
        const auto &first = runtime->get_instance("first");
        const auto &second = runtime->get_instance("second");
        TORCH_CHECK(first.get_part_runtime().get() == &part->get_runtime());
        TORCH_CHECK(first.get_part_runtime() == second.get_part_runtime());
        TORCH_CHECK(first.get_part_runtime()->m_elements_runtime.size() == 1);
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
        material.set_parameters(torchfea::LinearElasticParameters(torch::tensor(12., torch::kDouble),
                                                                   torch::tensor(.25, torch::kDouble)));
        torchfea::FEAController other_controller(make_instance_definition(mesh));
        auto &other_part = other_controller.build_assembly().get_part("part");
        other_part.set_parameters(part->get_parameters());
        dynamic_cast<torchfea::C3D4 &>(other_part.get_element("tet")).get_material().set_parameters(
            dynamic_cast<const torchfea::LinearElastic &>(material).get_parameters());
        other_controller.get_assembly().build_runtimes();
        auto *const other = &other_controller.get_assembly().get_runtime();
        TORCH_CHECK(runtime->get_instance("first").get_part_runtime() == reference_snapshot);
        TORCH_CHECK(other->get_instance("first").get_part_runtime() != reference_snapshot);
        TORCH_CHECK(torch::allclose(runtime->assemble_rgc_force(coordinates), system.m_force));
        TORCH_CHECK(!torch::allclose(other->assemble_rgc_force(coordinates), system.m_force));
        const auto offset = runtime->get_rgc_slice("second").first;
        const auto placement = controller.get_assembly().get_instance("second").get_shared_runtime();
        TORCH_CHECK(static_cast<uint64_t>(offset) == first.get_num_rgc_dofs() &&
                    placement->get_rgc_slice().first == offset);
        controller.get_assembly().build_runtimes();
        TORCH_CHECK(reference_snapshot != part->get_shared_runtime());
        TORCH_CHECK(placement->get_part_runtime() == reference_snapshot);
        const auto &rebuilt = controller.get_assembly().get_runtime();
        TORCH_CHECK(torch::allclose(rebuilt.assemble_rgc_force(coordinates),
                                    other->assemble_rgc_force(coordinates)));

        torchfea::AssemblyDefinition invalid_definition;
        invalid_definition.m_instances_def.try_emplace(
            "instance", std::make_shared<torchfea::InstanceDefinition>("missing"));
        const auto revision = rebuilt.get_revision();
        const auto accepted_force = rebuilt.assemble_rgc_force(coordinates);
        bool rejected = false;
        try
        {
            invalid_definition.create_component();
        }
        catch (const std::out_of_range &)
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
    check_quadratic_interpolation();
    check_direct_part_lifetime();
    check_model_parents();
    check_parameter_isolation();
    check_parameter_gradients();
    check_runtime_parameter_copies();
    check_retained_runtimes();
    check_assembly_lifetime();
    check_runtime_devices();
    check_instance_runtimes();
    check_controller_lifetime();
}
