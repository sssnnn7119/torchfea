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
#include "part/surface/base_surface.h"
#include "part/elements/materials/linear_elastic.h"
#include "serialization/archive.h"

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

    static_assert(std::is_abstract_v<torchfea::ComponentDefinition>);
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
    static_assert(std::is_base_of_v<torchfea::AssemblyMember, torchfea::Instance>);
    static_assert(std::is_base_of_v<torchfea::AssemblyMember, torchfea::BaseLoad>);
    static_assert(!std::is_base_of_v<torchfea::AssemblyMember, torchfea::BaseElement>);
    static_assert(!std::is_base_of_v<torchfea::AssemblyMember, torchfea::Part>);
    static_assert(std::is_base_of_v<torchfea::EnergyProvider, torchfea::BaseElement>);
    static_assert(std::is_base_of_v<torchfea::EnergyProvider, torchfea::BaseLoad>);

    /// The unit spring has no continuous inputs.
    struct PointSpringParameters final : torchfea::ElementParameters
    {
        using Model = PointSpring; ///< Model accepting these inputs.

        PointSpringParameters clone() const { return *this; }

        PointSpringParameters detached() const { return *this; }
    };

    /// Connectivity and factory for the custom single-node spring.
    struct PointSpringDefinition final : torchfea::ElementDefinition,
                                         std::enable_shared_from_this<PointSpringDefinition>
    {
        using Model = PointSpring; ///< Model created by this definition.

        static constexpr std::string_view m_type = "PointSpring"; ///< Test-only element type name.

        PointSpringParameters m_parameters; ///< Initial spring inputs.

        using ElementDefinition::ElementDefinition;

        /// @return Independent spring definition.
        std::shared_ptr<const torchfea::ElementDefinition> clone() const override
        {
            return std::make_shared<PointSpringDefinition>(*this);
        }

        /// @return Spring retaining this frozen snapshot.
        std::shared_ptr<torchfea::BaseElement> _create_component() const override;

        /// @return Type name for this test definition.
        std::string_view get_type() const noexcept override { return m_type; }

        /// Writes the spring's attachment node.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(torchfea::archive::Writer &p_out) const override { p_out.integer(this->m_elems.at(0).at(0)); }

        /// Restores the local spring attachment into a new block.
        /// @param[in,out] p_in Archive positioned after the element tag.
        /// @return True after reading the attachment.
        bool read_fields(torchfea::archive::Reader &p_in)
        {
            this->m_elems = {{p_in.integer()}};
            return true;
        }
    };

    /// Test-only point spring acting on a single displacement coordinate.
    /// Point element exercising part construction independently of the solid element hierarchy.
    class PointSpring final : public torchfea::BaseElement
    {
    public:
        /// Returns the single spring in this block.
        int64_t get_num_elements() const override { return 1; }

        /// Returns the single attachment node.
        int64_t get_num_nodes_per_element() const override { return 1; }

        /// Evaluates the unit spring energy.
        /// @param[in] p_assembly Prepared device cache.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override
        {
            return p_rgc.index_select(0, this->m_index).square().sum() / 2;
        }

        /// Evaluates the restoring force at the attachment coordinate.
        /// @param[in] p_assembly Prepared device cache.
        torchfea::ForceContribution get_force(const torch::Tensor &p_rgc) const override
        {
            return {this->m_index, p_rgc.index_select(0, this->m_index)};
        }

        /// Returns the spring force and unit tangent.
        /// @param[in] p_assembly Prepared device cache.
        torchfea::ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override
        {
            return {this->get_force(p_rgc), torch::stack({this->m_index, this->m_index}),
                    torch::ones({1}, p_rgc.options())};
        }

        using Model = PointSpring;                ///< Concrete model.
        using Definition = PointSpringDefinition; ///< Persistent inputs.
        using Parameters = PointSpringParameters; ///< Working inputs.

        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definition; }

        /// @return Independent working inputs retaining autograd history.
        Parameters get_parameters() const { return this->m_definition->m_parameters.clone(); }

        /// Prepares the local coordinate index of this spring.
        void prepare() override { this->m_index = index_tensor(this->get_local_rgc_indices()).flatten(); }

        /// Shares the spring definition and transfers the prepared index.
        std::shared_ptr<torchfea::BaseElement> shallow_copy(torch::Device p_device) const override
        {
            auto copy = std::shared_ptr<PointSpring>(new PointSpring(this->m_definition));
            copy->m_device = p_device;
            if (this->m_index.defined())
            {
                copy->m_index = this->m_index.to(p_device);
            }
            return copy;
        }

        PointSpring(const PointSpring &) = delete;

        PointSpring &operator=(const PointSpring &) = delete;

        /// A point spring has no boundary faces.
        std::span<const std::span<const int64_t>> get_surface_nodes() const override { return {}; }

    private:
        std::shared_ptr<const PointSpringDefinition> m_definition; ///< Retained topology.
        torch::Tensor m_index;                                     ///< Attachment coordinate.

        /// @param[in] p_definition Spring attached to the first translation of one node.
        explicit PointSpring(std::shared_ptr<const PointSpringDefinition> p_definition)
            : m_definition(std::move(p_definition))
        {
            const auto node = this->get_definition().m_elems.at(0).at(0);
            this->m_local_rgc_indices =
                std::make_shared<const torchfea::ElementDofs>(torchfea::ElementDofs{{3 * node}, {1, 1, 1}});
        }

        friend struct PointSpringDefinition;
    };

    std::shared_ptr<torchfea::BaseElement> PointSpringDefinition::_create_component() const
    {
        return std::shared_ptr<PointSpring>(new PointSpring(this->shared_from_this()));
    }

    /// Verifies preparation and device transfer of a non-solid block in a part.
    void check_point_element_dispatch()
    {
        using namespace torchfea;
        PartDefinition definition{PartParameters(torch::zeros({2, 3}, torch::kDouble))};
        const auto name = definition.add_element(PointSpringDefinition(std::vector<std::vector<int64_t>>{{1}}));
        TORCH_CHECK(name == "PointSpring_0");
        archive::Writer output;
        definition.serialize(output);
        archive::Reader before(output.m_data);
        TORCH_CHECK(!PartDefinition::deserialize(before));
        TORCH_CHECK(ElementDefinition::register_type<PointSpringDefinition>());
        TORCH_CHECK(!ElementDefinition::register_type<PointSpringDefinition>());
        archive::Reader after(output.m_data);
        const auto restored = PartDefinition::deserialize(after);
        TORCH_CHECK(restored);
        after.finish();
        const auto assembly = test::mesh_assembly(PartDefinition(*restored));
        auto *const part = &assembly->get_part("part");
        auto &model = dynamic_cast<PointSpring &>(part->get_element(name));
        TORCH_CHECK(model.get_local_rgc_indices().m_indices.at(0) == 3);
        TORCH_CHECK(model.get_parent().lock().get() == part);
        assembly->prepare();
        const auto local = assembly->shallow_copy(torch::kMeta);
        TORCH_CHECK(local->get_part("part").get_element(name).get_device().is_meta());
        const auto &spring = part->get_element(name);
        TORCH_CHECK(spring.get_num_nodes_per_element() == 1);
        TORCH_CHECK(spring.get_potential_energy(torch::arange(6, torch::kDouble)).item<double>() == 4.5);
    }

    static_assert(std::is_same_v<torchfea::Pressure::Model, torchfea::Pressure>);
    static_assert(std::is_same_v<torchfea::PressureDefinition::Model, torchfea::Pressure>);
    static_assert(std::is_same_v<torchfea::PressureParameters::Model, torchfea::Pressure>);
    static_assert(std::is_base_of_v<torchfea::BaseLoad, torchfea::Pressure>);
    static_assert(std::is_base_of_v<torchfea::LoadDefinition, torchfea::PressureDefinition>);
    static_assert(std::is_base_of_v<torchfea::LoadParameters, torchfea::PressureParameters>);

    static_assert(std::is_same_v<torchfea::C3D4::Definition, torchfea::C3D4Definition>);
    static_assert(std::is_same_v<torchfea::C3D4::Parameters, torchfea::C3D4Parameters>);
    static_assert(std::is_same_v<torchfea::C3D4Definition::Model, torchfea::C3D4>);
    static_assert(std::is_same_v<decltype(std::declval<const torchfea::LoadDefinition &>().create_component()),
                                 std::shared_ptr<torchfea::BaseLoad>>);

    /// Verifies shared element ownership and definition transfer through the common component protocol.
    void check_definition_ownership()
    {
        using namespace torchfea;
        const auto nodes = torch::cat({torch::zeros({1, 3}, torch::kDouble), torch::eye(3, torch::kDouble)});
        const auto material =
            std::make_shared<LinearElasticDefinition>(LinearElasticParameters(torch::tensor(10.), torch::tensor(.25)));
        auto element = std::make_shared<C3D4Definition>(std::vector<std::vector<int64_t>>{{0, 1, 2, 3}}, material);
        PartDefinition definition{PartParameters(nodes)};
        definition.set_element(element, "tet");
        const auto &block_def = definition.get_elements().at("tet");
        const auto assembly = test::mesh_assembly(definition);
        const Element3D &block = dynamic_cast<const C3D4 &>(assembly->get_part("part").get_element("tet"));
        TORCH_CHECK(&block.get_definition() != block_def.get());
        TORCH_CHECK(&block.get_definition() ==
                    assembly->get_part("part").get_definition().get_elements().at("tet").get());
        assembly->prepare();
        const auto original = std::dynamic_pointer_cast<const C3D4>(block.shallow_copy(torch::kCPU));
        TORCH_CHECK(original && original->m_weights.is_same(block.m_weights));
        TORCH_CHECK(torch::equal(original->quadrature().m_weights, block.quadrature().m_weights));

        // Construct each geometry from the edited mesh. The original component remains usable.
        auto edited = definition;
        edited.m_parameters = PartParameters(-nodes);
        const auto invalid = test::mesh_assembly(edited);
        bool rejected = false;
        try
        {
            invalid->prepare();
        }
        catch (const c10::Error &)
        {
            rejected = true;
        }
        TORCH_CHECK(rejected && !invalid->is_prepared());
        TORCH_CHECK(!invalid->shallow_copy(torch::kCPU)->is_prepared());
        TORCH_CHECK(assembly->is_prepared());
        edited.m_parameters = PartParameters(nodes * torch::tensor({2., 1., 1.}));
        const auto rebuilt = test::mesh_assembly(edited);
        rebuilt->prepare();
        const auto &updated = dynamic_cast<const Element3D &>(rebuilt->get_part("part").get_element("tet"));
        TORCH_CHECK(original.get() != &block);
        TORCH_CHECK(torch::allclose(updated.get_weights(), 2. * original->get_weights()));
        static_assert(std::is_same_v<decltype(element->create_component()), std::shared_ptr<BaseElement>>);
        static_assert(std::is_same_v<decltype(block_def->create_component()), std::shared_ptr<BaseElement>>);
        const ElementDefinition &erased = *block_def;
        const auto from_base = erased.create_component();
        TORCH_CHECK(dynamic_cast<const C3D4 *>(from_base.get()) && &from_base->get_definition() != &erased);
        AssemblyDefinition tree;
        tree.add_part(PartDefinition(definition), "mesh");
        const auto model = tree.create_component();
        auto *const part = &model->get_part("mesh");
        const auto &part_element = dynamic_cast<const C3D4 &>(part->get_element("tet"));
        TORCH_CHECK(part->get_parent().lock() == model);
        TORCH_CHECK(part_element.get_parent().lock().get() == part);
        TORCH_CHECK(part_element.get_material().get_parent().lock().get() == &part_element);
        auto copied_def = definition;
        TORCH_CHECK(copied_def.get_elements().at("tet") == element);
        TORCH_CHECK(element->get_materials().at("material_0") == material);
        copied_def.m_parameters.m_nodes.zero_();
        TORCH_CHECK(torch::equal(definition.m_parameters.m_nodes, nodes));
        TORCH_CHECK(&part->get_element("tet").get_definition() != definition.get_elements().at("tet").get());

        const Component &component = *part;
        static_assert(std::is_same_v<decltype(part->get_definition()), const PartDefinition &>);
        TORCH_CHECK(&component.get_definition() == &part->get_definition());
        TORCH_CHECK(&part_element.get_material().get_definition() != material.get());

        // Retained mutable aliases must be isolated even when the root has a shared owner.
        auto owner = std::make_shared<AssemblyDefinition>(tree);
        const auto frozen = owner->create_component();
        const auto identity = frozen->get_definition().get_model_hash();
        owner->get_parts().at("mesh")->m_parameters.m_nodes.mul_(2.);
        material->m_parameters.m_E.fill_(20.);
        element->m_elems[0][0] = 1;
        owner->add_part(PartDefinition(PartParameters(nodes)), "extra");
        TORCH_CHECK(frozen->get_definition().get_model_hash() == identity);
        TORCH_CHECK(frozen->get_definition().get_parts().size() == 1);
        const auto &frozen_part = frozen->get_part("mesh");
        TORCH_CHECK(torch::equal(frozen_part.get_nodes(), nodes));
        const auto &frozen_block = dynamic_cast<const C3D4 &>(frozen_part.get_element("tet"));
        TORCH_CHECK(frozen_block.get_definition().m_elems.front().front() == 0);
        TORCH_CHECK(
            dynamic_cast<const LinearElastic &>(frozen_block.get_material()).get_parameters().m_E.item<double>() ==
            10.);
        element->m_elems[0][0] = 0;
        const auto replacement = owner->create_component();
        TORCH_CHECK(replacement->get_definition().get_model_hash() != identity);
        TORCH_CHECK(torch::equal(replacement->get_part("mesh").get_nodes(), nodes * 2.));
    }

    /// Compares shared edge numbering, selections and geometry gradients with Python's mixed-block conversion.
    void check_quadratic_interpolation()
    {
        using namespace torchfea;
        const auto nodes = torch::tensor({{0., 0., 0.},
                                          {1., 0., 0.},
                                          {1., 1., 0.},
                                          {0., 1., 0.},
                                          {0., 0., 1.},
                                          {1., 0., 1.},
                                          {1., 1., 1.},
                                          {0., 1., 1.}},
                                         torch::kDouble)
                               .requires_grad_(true);
        const auto material =
            std::make_shared<LinearElasticDefinition>(LinearElasticParameters(torch::tensor(10.), torch::tensor(.25)));
        PartDefinition mesh{PartParameters(nodes)};
        mesh.add_element(C3D4Definition(std::vector<std::vector<int64_t>>{{1, 3, 0, 5}}, material), "tet");
        mesh.add_element(C3D6Definition(std::vector<std::vector<int64_t>>{{0, 1, 3, 4, 5, 7}}, material), "wedge");
        mesh.add_element(C3D8Definition(std::vector<std::vector<int64_t>>{{0, 1, 2, 3, 4, 5, 6, 7}}, material), "hex");
        mesh.set_node_set({3, 2, 1, 0, 1}, "base");
        mesh.set_node_set({1}, "corner");
        mesh.add_surface(SurfaceDefinition({{"hex", {0}, 0}, {"tet", {0}, 0}}), "face");
        TORCH_CHECK(mesh.m_order == 1 && mesh.create_component()->get_nodes().size(0) == 8);
        mesh.m_order = 3;
        AssemblyDefinition definition;
        definition.add_part(PartDefinition(mesh), "mesh");
        definition.add_instance(InstanceDefinition("mesh"), "body");
        definition.add_boundary(BoundaryConditionDefinition("body", "base"), "fixed");
        FEAController controller(std::move(definition));
        auto &assembly = controller.initialize();
        TORCH_CHECK(assembly.get_instance("body").get_num_rgc_dofs() == 24 * 3);
        TORCH_CHECK(assembly.get_num_gc_dofs() == (24 - 9) * 3);
        TORCH_CHECK(assembly.get_num_rgc_dofs() == 24 * 3);
        TORCH_CHECK(!assembly.is_prepared() && assembly.get_rgc().numel() == 24 * 3);
        TORCH_CHECK(assembly.get_rgc().eq(0).all().item<bool>());
        auto *const part = &assembly.get_part("mesh");
        assembly.prepare();
        const auto first = assembly.shallow_copy(torch::kCPU, false);
        const auto second = assembly.shallow_copy(torch::kCPU, false);
        TORCH_CHECK(first->get_part("mesh").m_nodes.is_same(second->get_part("mesh").m_nodes));
        TORCH_CHECK(&first->get_part("mesh") != &second->get_part("mesh"));
        const auto &tet = dynamic_cast<const C3D10 &>(part->get_element("tet")).get_definition();
        const auto &wedge = dynamic_cast<const C3D15 &>(part->get_element("wedge")).get_definition();
        const auto &hex = dynamic_cast<const C3D20 &>(part->get_element("hex")).get_definition();
        TORCH_CHECK(tet.get_materials().at("material_0") != material && tet.m_elems.size() == 1);
        TORCH_CHECK(tet.m_elems.front() == std::vector<int64_t>({1, 3, 0, 5, 13, 9, 8, 14, 17, 11}));
        TORCH_CHECK(wedge.m_elems.front() ==
                    std::vector<int64_t>({0, 1, 3, 4, 5, 7, 8, 13, 9, 19, 22, 20, 10, 14, 18}));
        TORCH_CHECK(hex.m_elems.front() ==
                    std::vector<int64_t>({0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 9, 19, 21, 23, 20, 10, 14, 16, 18}));
        TORCH_CHECK(mesh.get_elements().at("tet")->m_elems.front().size() == 4);
        TORCH_CHECK(part->get_parameters().m_nodes.size(0) == 8 && part->get_nodes().requires_grad());
        TORCH_CHECK(tet.get_materials().at("material_0") ==
                    part->get_definition().get_elements().at("tet")->get_materials().at("material_0"));
        const auto local_model = part->shallow_copy(torch::kCPU);
        TORCH_CHECK(local_model->m_nodes.size(0) == 24 && torch::equal(local_model->m_nodes.slice(0, 0, 8), nodes));
        const auto &early_solid = dynamic_cast<const Element3D &>(local_model->get_element("tet"));
        const auto &early_face = local_model->get_surface("face").get_face(0);
        std::vector<uint8_t> active(72);
        part->set_required_DoFs(active);
        TORCH_CHECK(std::count(active.begin(), active.end(), 1) == 72);
        TORCH_CHECK(assembly.get_instance("body").get_num_rgc_dofs() == 72);
        TORCH_CHECK(early_solid.m_jacobian.defined() && early_face.m_jacobian.defined());
        TORCH_CHECK(torch::equal(local_model->m_nodes[8], (nodes[0] + nodes[1]) / 2));
        TORCH_CHECK(torch::equal(part->get_nodes(), nodes) && torch::equal(part->get_parameters().m_nodes, nodes));
        TORCH_CHECK(local_model->get_node_sets().at("base") == std::vector<int64_t>({0, 1, 2, 3, 8, 9, 12, 13, 15}));
        TORCH_CHECK(local_model->get_node_sets().at("corner") == std::vector<int64_t>({1}));
        TORCH_CHECK(part->get_surfaces("face").size() == 2);
        const auto gradient = torch::autograd::grad({local_model->m_nodes.sum()}, {nodes}).front();
        const auto expected = torch::tensor({3., 3., 2.5, 3.5, 2.5, 4., 2.5, 3.}, torch::kDouble);
        TORCH_CHECK(torch::equal(gradient, expected.unsqueeze(1).expand_as(nodes)));
        auto scaled = mesh;
        scaled.m_parameters = PartParameters(nodes * 2.);
        const auto rebuilt = scaled.create_component();
        rebuilt->prepare();
        TORCH_CHECK(torch::equal(rebuilt->m_nodes, local_model->m_nodes * 2.));

        // An adjacent linear block must use the midside nodes supplied by a quadratic block.
        PartDefinition mixed{PartParameters(local_model->m_nodes), 2};
        mixed.add_element(C3D20Definition(hex), "hex");
        mixed.set_element(mesh.get_elements().at("tet"), "tet");
        const auto joined_assembly = test::mesh_assembly(std::move(mixed));
        joined_assembly->prepare();
        const auto *joined = &joined_assembly->get_part("part");
        TORCH_CHECK(joined->m_nodes.size(0) == 27);
        TORCH_CHECK(joined->get_element("tet").get_definition().m_elems.front().at(6) == 8);
    }

    /// Checks stable definition identity throughout the controller-owned model.
    void check_direct_part_lifetime()
    {
        using namespace torchfea;
        AssemblyDefinition definition;
        definition.add_part(torchfea::PartDefinition(PartParameters(torch::zeros({1, 3}, torch::kDouble))), "part");
        const auto placement = std::make_shared<InstanceDefinition>("part");
        definition.set_instance(placement, "instance");
        definition.set_instance(placement, "other");
        FEAController controller(definition);
        auto &assembly = controller.initialize();
        const auto &root = assembly.get_definition();
        TORCH_CHECK(&root != &definition);
        TORCH_CHECK(root.get_parts().at("part").get() == &assembly.get_part("part").get_definition());
        TORCH_CHECK(root.get_instances().at("instance").get() == &assembly.get_instance("instance").get_definition());
        TORCH_CHECK(&assembly.get_part("part") == &assembly.get_instance("instance").get_part());
        assembly.prepare();
        TORCH_CHECK(&assembly.get_part("part") == assembly.get_instance("instance").get_shared_part().get());
        TORCH_CHECK(&assembly.get_instance("other").get_definition() != placement.get());
        TORCH_CHECK(assembly.get_instance("instance").get_rgc_slice().first == 0 &&
                    assembly.get_instance("other").get_rgc_slice().first == 3);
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
            mesh->add_element(C3D4Definition(std::vector<std::vector<int64_t>>{}, std::move(material)), "solid");
            AssemblyDefinition definition;
            definition.set_part(std::move(mesh), "mesh");
            definition.add_instance(InstanceDefinition("mesh"), "copy");
            FEAController controller(std::move(definition));
            controller.initialize();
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
        TORCH_CHECK(dynamic_cast<const Assembly &>(*assembly).get_definition().get_parts().contains("mesh"));
        assembly.reset();
        TORCH_CHECK(part->get_parent().expired());
        TORCH_CHECK(instance_model->get_parent().expired());
        TORCH_CHECK(dynamic_cast<const InstanceDefinition &>(instance_model->get_definition()).m_part_name == "mesh");
        TORCH_CHECK(&dynamic_cast<const Part &>(*part).get_element("solid") == element.get());
        part.reset();
        TORCH_CHECK(element->get_parent().expired());
        const auto &solid = dynamic_cast<const C3D4 &>(*element);
        TORCH_CHECK(solid.get_material().get_parent().lock() == element);
        TORCH_CHECK(solid.get_definition().get_materials().at("material_0").get() ==
                    &solid.get_material().get_definition());
        element.reset();
        TORCH_CHECK(material_model->get_parent().expired());
        const auto &law = dynamic_cast<const LinearElastic &>(*material_model);
        TORCH_CHECK(law.get_definition().m_parameters.m_E.item<double>() == 10.);
    }

    /// Verifies isolation of constructor inputs, rebuilt components and queried parameter fields.
    void check_parameter_isolation()
    {
        auto nodes = torch::zeros({4, 3}, torch::kDouble);
        torchfea::PartParameters parameters(nodes);
        nodes.fill_(1.);
        TORCH_CHECK(parameters.m_nodes.eq(0.).all().item<bool>());

        torchfea::PartDefinition source(parameters);
        source.set_node_set({0, 1}, "base");
        const auto storage = source.m_parameters.m_nodes.const_data_ptr();
        const torchfea::PartDefinition part_def(std::move(source));
        TORCH_CHECK(part_def.m_parameters.m_nodes.const_data_ptr() == storage);
        TORCH_CHECK(part_def.get_node_sets().at("base") == std::vector<int64_t>({0, 1}));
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

        const auto rebuilt = torchfea::PartDefinition(parameters).create_component();
        parameters.m_nodes.fill_(4.);
        TORCH_CHECK(rebuilt->get_parameters().m_nodes.eq(2.).all().item<bool>());
    }

    /// Verifies gradients through all material fields before and after rebuilding a material.
    void check_parameter_gradients()
    {
        const auto young_modulus = torch::tensor(10., torch::kDouble).requires_grad_(true);
        const auto poisson_ratio = torch::tensor(.25, torch::kDouble).requires_grad_(true);
        const torchfea::LinearElasticDefinition material_def{
            torchfea::LinearElasticParameters(young_modulus, poisson_ratio)};
        const auto assembly = torchfea::test::mesh_assembly(
            torchfea::test::material_mesh(std::make_shared<torchfea::LinearElasticDefinition>(material_def)));
        auto &element = dynamic_cast<torchfea::C3D4 &>(assembly->get_part("part").get_element("block"));
        auto &material = dynamic_cast<torchfea::LinearElastic &>(element.get_material());
        TORCH_CHECK(material.get_parameters().m_E.requires_grad() && material.get_parameters().m_nu.requires_grad());
        TORCH_CHECK(material_def.m_parameters.m_E.data_ptr() != material.get_parameters().m_E.data_ptr());
        assembly->prepare();
        const auto deformation = (torch::eye(3, torch::kDouble) * 1.05).reshape({1, 1, 3, 3});
        const auto energy = material.strain_energy_density_C3(deformation).sum();
        const auto original_response = material.material_Constitutive_C3(deformation, true);
        const auto gradients = torch::autograd::grad({energy}, {young_modulus, poisson_ratio});
        TORCH_CHECK(torch::allclose(gradients[0], energy / young_modulus, 1e-12, 1e-12));
        TORCH_CHECK(gradients[1].isfinite().item<bool>() && gradients[1].abs().item<double>() > 0.);

        const auto updated_modulus = young_modulus * 2.;
        torchfea::LinearElasticParameters parameters(updated_modulus, poisson_ratio);
        const auto rebuilt = torchfea::LinearElasticDefinition(parameters).create_component();
        {
            const torch::NoGradGuard guard;
            parameters.m_E.zero_();
            parameters.m_nu.zero_();
            auto queried = material.get_parameters();
            queried.m_E.zero_();
            queried.m_nu.zero_();
        }
        TORCH_CHECK(torch::allclose(material.strain_energy_density_C3(deformation).sum(), energy));
        const auto retained_response = material.material_Constitutive_C3(deformation, true);
        TORCH_CHECK(torch::allclose(retained_response.first, original_response.first));
        TORCH_CHECK(torch::allclose(retained_response.second, original_response.second));
        rebuilt->prepare();
        const auto updated_energy = rebuilt->strain_energy_density_C3(deformation).sum();
        const auto updated_response = rebuilt->material_Constitutive_C3(deformation, true);
        const auto updated_gradient = torch::autograd::grad({updated_energy}, {young_modulus}).front();
        TORCH_CHECK(torch::allclose(updated_energy, energy * 2., 1e-12, 1e-12));
        TORCH_CHECK(torch::allclose(updated_gradient, updated_energy / young_modulus, 1e-12, 1e-12));
        TORCH_CHECK(torch::allclose(updated_response.first, original_response.first * 2., 1e-12, 1e-12));
        TORCH_CHECK(torch::allclose(updated_response.second, original_response.second * 2., 1e-12, 1e-12));
    }

    /// Verifies isolated pressure and reference-point local_model inputs and their design gradients.
    void check_worker_parameters()
    {
        using namespace torchfea;
        const auto nodes = torch::cat({torch::zeros({1, 3}, torch::kDouble), torch::eye(3, torch::kDouble)});
        const auto material = std::make_shared<LinearElasticDefinition>(
            LinearElasticParameters(torch::tensor(10., torch::kDouble), torch::tensor(.25, torch::kDouble)));
        PartDefinition mesh{torchfea::PartParameters(nodes)};
        mesh.add_element(C3D4Definition(std::vector<std::vector<int64_t>>{{0, 1, 2, 3}}, material), "tet");
        mesh.add_surface(SurfaceDefinition({{"tet", {0}, 0}, {"tet", {0}, 1}, {"tet", {0}, 2}, {"tet", {0}, 3}}),
                         "closed");
        AssemblyDefinition definition;
        definition.add_part(torchfea::PartDefinition(std::move(mesh)), "part");
        definition.add_instance(torchfea::InstanceDefinition("part", InstanceParameters()), "instance");
        const auto position = torch::tensor({.1, .2, .3}, torch::kDouble).requires_grad_(true);
        definition.add_reference_point(ReferencePointDefinition(ReferencePointParameters(position)), "point");
        definition.add_load(PressureDefinition("instance", "closed"), "pressure");
        auto assembly = definition.create_component();
        auto *const pressure = &dynamic_cast<Pressure &>(assembly->get_load("pressure"));
        const auto &instance = assembly->get_instance("instance");
        TORCH_CHECK(instance.get_parent().lock() == assembly && instance.get_num_rgc_dofs() == 0);
        TORCH_CHECK(&instance.get_part() == &assembly->get_part("part"));
        TORCH_CHECK(pressure->get_parent().lock() == assembly);
        TORCH_CHECK(pressure->get_surfaces() == instance.get_part().get_surfaces("closed"));
        assembly->initialize();
        TORCH_CHECK(instance.get_num_rgc_dofs() == 12);
        const torchfea::WorkCondition initial{
            "initial", {{"pressure", std::make_shared<PressureParameters>(torch::tensor(.7, torch::kDouble))}}};
        const torchfea::WorkCondition doubled{
            "doubled", {{"pressure", std::make_shared<PressureParameters>(torch::tensor(1.4, torch::kDouble))}}};
        assembly->prepare();
        auto &local_model = *assembly;
        TORCH_CHECK(!pressure->has_parameters());
        local_model.apply(nullptr, initial, 1.);
        TORCH_CHECK(pressure->has_parameters());
        const auto coordinates = local_model.gc_to_rgc(local_model.get_initial_gc());
        BaseLoad &load_model = *pressure;
        const auto initial_energy = std::as_const(load_model).get_potential_energy(coordinates);
        const auto initial_response = pressure->get_force_and_tangent(coordinates);
        // Workers share read-only geometry and isolate writable displacements and loads.
        const auto shared_part = assembly->get_part("part").shared_from_this();
        const auto shared_instance = assembly->get_instance("instance").shared_from_this();
        const auto local = local_model.shallow_copy(torch::kCPU);
        auto &copy = *local;
        const auto before = local_model.get_rgc();
        copy.gc_to_rgc(torch::ones_like(copy.get_initial_gc()));
        TORCH_CHECK(torch::equal(local_model.get_rgc(), before));
        TORCH_CHECK(&copy.get_part("part") == shared_part.get());
        TORCH_CHECK(&copy.get_instance("instance") == shared_instance.get());
        TORCH_CHECK(&copy.get_reference_point("point") == &local_model.get_reference_point("point"));
        auto &direct = dynamic_cast<Pressure &>(copy.get_load("pressure"));
        TORCH_CHECK(&direct != &local_model.get_load("pressure"));
        TORCH_CHECK(direct.get_parent().lock() == local);
        TORCH_CHECK(shared_instance->get_parent().lock() == assembly);
        TORCH_CHECK(torch::allclose(direct.get_potential_energy(coordinates), initial_energy));
        const auto surface = direct.get_surfaces().front();
        copy.apply(nullptr, doubled, 1.);
        TORCH_CHECK(direct.get_surfaces().front() == surface);
        TORCH_CHECK(
            torch::allclose(local_model.get_load("pressure").get_potential_energy(coordinates), initial_energy));
        TORCH_CHECK(torch::allclose(direct.get_potential_energy(coordinates), initial_energy * 2.));
        assembly->prepare();
        const auto magnitude = torch::tensor(2.1, torch::kDouble).requires_grad_(true);
        auto target = std::make_shared<PressureParameters>(magnitude);
        BaseLoad &load = load_model;
        TORCH_CHECK(!load.has_parameters());
        assembly->apply(nullptr, {"target", {{"pressure", target}}}, 1.);
        target->set_pressure(torch::zeros_like(magnitude));
        const auto current = load.get_parameter_values();
        TORCH_CHECK(current.dim() == 1 && current.numel() == 1 && torch::equal(current[0], magnitude));
        TORCH_CHECK(torch::autograd::grad({current.sum()}, {magnitude}, {}, true).front().item<double>() == 1.);
        const auto applied_energy = pressure->get_potential_energy(coordinates);
        const auto applied_response = pressure->get_force_and_tangent(coordinates);
        TORCH_CHECK(torch::allclose(applied_energy, initial_energy * 3.));
        TORCH_CHECK(target->get_pressure().item<double>() == 0.);
        TORCH_CHECK(torch::allclose(applied_response.m_force.m_values, initial_response.m_force.m_values * 3.));
        TORCH_CHECK(torch::allclose(applied_response.m_values, initial_response.m_values * 3.));
        const auto gradient = torch::autograd::grad({applied_energy}, {magnitude}).front();
        TORCH_CHECK(torch::allclose(gradient, applied_energy / magnitude, 1e-12, 1e-12));

        definition.set_reference_point(
            std::make_shared<ReferencePointDefinition>(ReferencePointParameters(position * 2.)), "point");
        TORCH_CHECK(torch::allclose(assembly->get_reference_point("point").get_node(), position));
        const auto rebuilt = definition.create_component();
        rebuilt->initialize();
        rebuilt->prepare();
        const auto &point = rebuilt->get_reference_point("point");
        {
            const torch::NoGradGuard guard;
            auto queried = point.get_node();
            queried.zero_();
        }
        TORCH_CHECK(torch::allclose(point.get_node(), position * 2.));
        const auto position_gradient = torch::autograd::grad({point.get_node().sum()}, {position}).front();
        TORCH_CHECK(torch::allclose(position_gradient, torch::full_like(position, 2.)));

        // The local assembly keeps shared geometry alive without retaining its source.
        const std::weak_ptr<const Assembly> source = assembly;
        const auto transferred = assembly->shallow_copy(torch::kMeta);
        TORCH_CHECK(transferred->get_part("part").m_nodes.is_meta());
        TORCH_CHECK(transferred->get_instance("instance").get_parent().lock() == transferred);
        TORCH_CHECK(transferred->get_instance("instance").get_shared_part().get() == &transferred->get_part("part"));
        TORCH_CHECK(transferred->get_reference_point("point").m_node.is_meta());
        TORCH_CHECK(transferred->get_load("pressure").get_device().is_meta());
        TORCH_CHECK(&transferred->get_part("part").get_definition() == &shared_part->get_definition());
        assembly.reset();
        TORCH_CHECK(source.expired());
        TORCH_CHECK(copy.get_instance("instance").get_nodes().size(0) == 4);
        TORCH_CHECK(torch::allclose(direct.get_potential_energy(coordinates), initial_energy * 2.));
    }

    /// Verifies solver and model ownership, runtime rebuilds and source-input lifetime.
    void check_controller_lifetime()
    {
        {
            torchfea::AssemblyDefinition definition;
            definition.add_part(
                torchfea::PartDefinition(torchfea::PartParameters(torch::zeros({1, 3}, torch::kDouble))), "part");
            torchfea::FEAController controller(std::move(definition));
            TORCH_CHECK(!controller.has_assembly());
            const auto initial_model = controller.initialize().shared_from_this();
            const auto *expected = &controller.get_assembly().get_part("part");
            const auto &rebuilt = controller.get_assembly();
            const auto local = rebuilt.shallow_copy(torch::kCPU);
            local->prepare();
            TORCH_CHECK(!rebuilt.is_prepared() && local->is_prepared());
            TORCH_CHECK(&local->get_part("part") != expected);
            TORCH_CHECK(&local->get_part("part").get_definition() == &expected->get_definition());
            TORCH_CHECK(std::as_const(controller).get_assembly().get_definition().get_instances().empty());
            TORCH_CHECK(&controller.get_assembly().get_part("part") == expected);
            controller.get_solver().add_step({"root", {}});
            const auto gc0 = rebuilt.get_initial_gc();
            const auto nodes = torch::ones({1, 3}, torch::kDouble);
            auto edited =
                std::make_shared<torchfea::PartDefinition>(*controller.get_definition().get_parts().at("part"));
            edited->m_parameters = torchfea::PartParameters(nodes);
            controller.get_definition().set_part(edited, "part");
            const auto &prepared = controller.initialize();
            TORCH_CHECK(&prepared == &controller.get_assembly());
            TORCH_CHECK(&controller.get_assembly() != initial_model.get());
            TORCH_CHECK(&controller.get_assembly().get_part("part") != expected);
            TORCH_CHECK(controller.get_assembly().get_part("part").get_parent().lock().get() ==
                        &controller.get_assembly());
            TORCH_CHECK(!prepared.is_prepared());
            TORCH_CHECK(torch::equal(prepared.get_part("part").get_nodes(), nodes));
            TORCH_CHECK(controller.get_solver().get_results().empty());
            const auto prepared_model = prepared.weak_from_this();
            controller.get_solver().set_initial_guess({{"root", gc0}});
            const auto states = controller.solve();
            TORCH_CHECK(prepared_model.lock().get() == &controller.get_assembly());
            TORCH_CHECK(!controller.get_assembly().is_prepared());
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
            TORCH_CHECK(!other_prepared.is_prepared());
            const auto first_model = other_prepared.weak_from_this();
            other_controller.get_solver().add_step({"independent", {}});
            TORCH_CHECK(other_controller.solve().front().m_converged);
            TORCH_CHECK(first_model.lock().get() == &other_controller.get_assembly());
            TORCH_CHECK(!other_controller.get_assembly().is_prepared());
            TORCH_CHECK(&other_controller.get_assembly() != &controller.get_assembly());
            TORCH_CHECK(controller.get_solver().get_result("root").m_gc.defined());

            // Reject an unknown root before dispatching any work.
            bool invalid_root = false;
            try
            {
                controller.get_solver().set_initial_guess({{"missing", gc0}});
                controller.solve();
            }
            catch (const c10::Error &error)
            {
                invalid_root = std::string(error.what()).find("Unknown work condition: missing") != std::string::npos;
            }
            TORCH_CHECK(invalid_root && !controller.get_assembly().is_prepared());
            TORCH_CHECK(!controller.get_assembly().get_part("part").m_nodes.defined());
        }
    }

    /// Creates two placements of one shared part for independent cache verification.
    ///
    /// @param[in] p_part Shared source mesh directly referenced by both placements.
    /// @return Fresh assembly inputs with separate identity and rotated placements.
    torchfea::AssemblyDefinition make_instance_definition(const torchfea::PartDefinition &p_part)
    {
        torchfea::AssemblyDefinition definition;
        definition.add_part(torchfea::PartDefinition(p_part), "part");
        definition.add_instance(torchfea::InstanceDefinition("part", torchfea::InstanceParameters()), "first");
        definition.add_instance(torchfea::InstanceDefinition(
                                    "part", torchfea::InstanceParameters(torch::tensor({2., 0., 0.}, torch::kDouble),
                                                                         torch::tensor({0., 0., .2}, torch::kDouble))),
                                "second");
        return definition;
    }

    /// Verifies placement, geometry and force calculations for a shared part.
    void check_instance_calculations()
    {
        const auto nodes = torch::cat({torch::zeros({1, 3}, torch::kDouble), torch::eye(3, torch::kDouble)});
        const auto material_def = std::make_shared<torchfea::LinearElasticDefinition>(
            torchfea::LinearElasticParameters(torch::tensor(10., torch::kDouble), torch::tensor(.25, torch::kDouble)));
        torchfea::PartDefinition mesh{torchfea::PartParameters(nodes)};
        mesh.add_element(torchfea::C3D4Definition(std::vector<std::vector<int64_t>>{{0, 1, 2, 3}}, material_def),
                         "tet");
        torchfea::FEAController controller(make_instance_definition(mesh));
        auto *part = &controller.initialize().get_part("part");
        const auto &first_model = controller.get_assembly().get_instance("first");
        const auto &second_model = controller.get_assembly().get_instance("second");
        const auto &local = part->get_element("tet").get_local_rgc_indices();
        const auto first_dofs = first_model.get_element_rgc_indices("tet");
        const auto second_dofs = second_model.get_element_rgc_indices("tet");
        TORCH_CHECK((local.m_shape == std::array<int64_t, 3>{1, 4, 3}));
        TORCH_CHECK(first_dofs.m_indices == local.m_indices);
        TORCH_CHECK(second_dofs.m_indices == second_model.get_element_gc_indices("tet").m_indices);
        for (int64_t index = 0; index < 12; ++index)
        {
            TORCH_CHECK(local.m_indices.at(index) == index && second_dofs.m_indices.at(index) == index + 12);
        }
        TORCH_CHECK(controller.get_assembly().get_num_rgc_dofs() == 24);
        TORCH_CHECK(controller.get_assembly().get_num_gc_dofs() == 24);
        controller.get_assembly().prepare();
        auto *const local_model = &controller.get_assembly();
        const auto &first = local_model->get_instance("first");
        const auto &second = local_model->get_instance("second");
        TORCH_CHECK(first.get_shared_part().get() == &*part);
        TORCH_CHECK(first.get_shared_part() == second.get_shared_part());
        TORCH_CHECK(first.get_part().get_definition().get_elements().size() == 1);
        const auto reference_snapshot = part->shared_from_this();

        const auto trial = (torch::arange(24, torch::kDouble).sin() * .02).requires_grad_(true);
        const auto direction = torch::arange(24, torch::kDouble).cos();
        const auto energy = local_model->total_potential_energy(trial);
        const auto gradient = torch::autograd::grad({energy}, {trial}, {}, true, true).front();
        const auto response = local_model->assemble_rgc_system(trial);
        TORCH_CHECK(torch::allclose(response.m_force, gradient, 1e-10, 1e-10));
        const auto tangent = torch::zeros_like(trial).index_add(
            0, response.m_indices[0], response.m_values * direction.index_select(0, response.m_indices[1]));
        const auto curvature = torch::autograd::grad({(gradient * direction).sum()}, {trial}, {}, true).front();
        TORCH_CHECK(torch::allclose(tangent, curvature, 1e-10, 1e-10));
        const auto difference = (local_model->assemble_rgc_force(trial.detach() + 1e-6 * direction) -
                                 local_model->assemble_rgc_force(trial.detach() - 1e-6 * direction)) /
                                2e-6;
        TORCH_CHECK(torch::allclose(tangent, difference, 1e-7, 1e-8));
        auto coordinates = local_model->get_initial_gc();
        coordinates.slice(0, 0, 12).copy_(torch::arange(12, torch::kDouble) * .001);
        const auto system = local_model->assemble_rgc_system(coordinates);
        TORCH_CHECK(system.m_force.slice(0, 0, 12).abs().max().item<double>() > 0.);
        TORCH_CHECK(system.m_force.slice(0, 12).eq(0.).all().item<bool>());
        TORCH_CHECK((system.m_indices[0] / 12).floor().eq((system.m_indices[1] / 12).floor()).all().item<bool>());

        mesh.m_parameters = torchfea::PartParameters(nodes * 1.1);
        material_def->m_parameters.m_E.fill_(12.);
        torchfea::FEAController other_controller(make_instance_definition(mesh));
        other_controller.initialize();
        other_controller.get_assembly().prepare();
        auto *const other = &other_controller.get_assembly();
        TORCH_CHECK(local_model->get_instance("first").get_shared_part() == reference_snapshot);
        TORCH_CHECK(other->get_instance("first").get_shared_part() != reference_snapshot);
        TORCH_CHECK(torch::allclose(local_model->assemble_rgc_force(coordinates), system.m_force));
        TORCH_CHECK(!torch::allclose(other->assemble_rgc_force(coordinates), system.m_force));
        const auto offset = local_model->get_rgc_slice("second").first;
        const auto placement = controller.get_assembly().get_instance("second").shared_from_this();
        TORCH_CHECK(static_cast<uint64_t>(offset) == first_model.get_num_rgc_dofs() &&
                    placement->get_rgc_slice().first == offset);
        controller.get_assembly().prepare();
        TORCH_CHECK(reference_snapshot == part->shared_from_this());
        TORCH_CHECK(placement->get_shared_part() == reference_snapshot);
        TORCH_CHECK(torch::allclose(local_model->assemble_rgc_force(coordinates), system.m_force));
        controller.get_definition().set_part(std::make_shared<torchfea::PartDefinition>(mesh), "part");
        auto &rebuilt = controller.initialize();
        rebuilt.prepare();
        TORCH_CHECK(torch::allclose(rebuilt.assemble_rgc_force(coordinates), other->assemble_rgc_force(coordinates)));

        torchfea::AssemblyDefinition invalid_definition;
        invalid_definition.add_instance(torchfea::InstanceDefinition("missing"), "instance");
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
        TORCH_CHECK(rejected);
        TORCH_CHECK(torch::allclose(rebuilt.assemble_rgc_force(coordinates), accepted_force));
    }
} // namespace

/// Runs parameter ownership, autograd and component-local_model regression checks.
///
/// @return Zero after all checks succeed; failed checks raise a Torch exception.
int main()
{
    check_controller_lifetime();
    check_point_element_dispatch();
    check_definition_ownership();
    check_quadratic_interpolation();
    check_direct_part_lifetime();
    check_model_parents();
    check_parameter_isolation();
    check_parameter_gradients();
    check_worker_parameters();
    check_instance_calculations();
}
