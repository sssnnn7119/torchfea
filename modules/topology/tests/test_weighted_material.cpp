#include "assembly_fixture.h"
#include "controller.h"
#include "inp/inp.h"
#include "part/elements/dimension3/c3d8.h"
#include "part/elements/materials/linear_elastic.h"
#include "part/elements/materials/ogden.h"
#include "serialization/archive.h"
#include "topology/weighted_material.h"

#include <torch/csrc/autograd/autograd.h>

#include <limits>
#include <memory>

namespace
{
    using namespace torchfea;
    using namespace torchfea::topology;

    /// @param[in] p_x Numeric input.
    /// @return Double-precision scalar for material inputs.
    torch::Tensor scalar(const double p_x)
    {
        return torch::tensor(p_x, torch::kDouble);
    }

    /// @param[in] p_action Operation expected to fail.
    /// @param[in] p_message Expected diagnostic fragment.
    void reject(const auto &p_action, const std::string &p_message)
    {
        try
        {
            p_action();
        }
        catch (const std::exception &error)
        {
            TORCH_CHECK(std::string(error.what()).find(p_message) != std::string::npos, error.what());
            return;
        }
        TORCH_CHECK(false, "Expected rejection: ", p_message);
    }

    /// Builds three cells with volumes 1, 1 and 8. Two materials overlap on rows 0 and 2.
    /// @param[in] p_ratio Optional matrix weights.
    /// @param[in] p_empty Selects an empty matrix region for validation tests.
    /// @param[in] p_modulus Matrix modulus.
    /// @return Definition with overlapping matrix and fiber regions.
    PartDefinition mesh(const torch::Tensor &p_ratio = {}, const bool p_empty = false,
                        const torch::Tensor &p_modulus = scalar(12.))
    {
        const auto cube = torch::tensor({{0., 0., 0.},
                                         {1., 0., 0.},
                                         {1., 1., 0.},
                                         {0., 1., 0.},
                                         {0., 0., 1.},
                                         {1., 0., 1.},
                                         {1., 1., 1.},
                                         {0., 1., 1.}},
                                        torch::kDouble);
        PartDefinition part{PartParameters(torch::cat({cube, cube + 2., 2. * cube + 4.}))};
        C3D8Definition block(
            {{0, 1, 2, 3, 4, 5, 6, 7}, {8, 9, 10, 11, 12, 13, 14, 15}, {16, 17, 18, 19, 20, 21, 22, 23}});
        const LinearElasticDefinition material(LinearElasticParameters(scalar(12.), scalar(.25)));
        block.add_material(material, "fiber");
        const auto rows = p_empty ? std::vector<int64_t>{} : std::vector<int64_t>{2, 0};
        if (p_ratio.defined())
        {
            const LinearElasticDefinition matrix(LinearElasticParameters(p_modulus, scalar(.25)));
            block.add_material(WeightedMaterialDefinition(matrix, WeightedMaterialParameters(p_ratio)), "matrix", rows);
        }
        else
        {
            block.add_material(material, "matrix", rows);
        }
        part.add_element(std::move(block), "block");
        return part;
    }

    /// @param[in] p_assembly Model prepared from the mesh fixture.
    /// @return Solid block containing both regions.
    const C3D8 &solid(const Assembly &p_assembly)
    {
        return dynamic_cast<const C3D8 &>(p_assembly.get_part("part").get_element("block"));
    }

    /// Checks the 64-record nesting limit and reuses the writer after a rejected outer layer.
    void check_nested_archive()
    {
        std::shared_ptr<const MaterialDefinition> law =
            std::make_shared<LinearElasticDefinition>(LinearElasticParameters(scalar(12.), scalar(.25)));
        const WeightedMaterialParameters weights(scalar(.5));
        for (int depth = 1; depth < 64; ++depth)
        {
            law = std::make_shared<WeightedMaterialDefinition>(law, weights);
        }

        const WeightedMaterialDefinition excessive(law, weights);
        archive::Writer output;
        reject([&] { excessive.serialize(output); }, "Excessive archive nesting");
        output.m_data.clear();
        law->serialize(output);
        archive::Reader input(output.m_data);
        const auto restored = MaterialDefinition::deserialize(input);
        input.finish();
        archive::Writer copy;
        restored->serialize(copy);
        TORCH_CHECK(copy.m_data == output.m_data);

        // Prefix one extra layer to exercise the reader's depth check independently.
        archive::Writer malformed;
        malformed.text("WeightedMaterial");
        malformed.tensor(weights.m_material_ratio);
        malformed.m_data += output.m_data;
        archive::Reader nested(malformed.m_data);
        reject([&] { MaterialDefinition::deserialize(nested); }, "Excessive archive nesting");
    }

    /// Checks model binding, regional weights and read-only caches across nested custom materials.
    void check_nested_material()
    {
        const LinearElasticDefinition base(LinearElasticParameters(scalar(12.), scalar(.25)));
        const auto ratios = torch::tensor({{.2}, {.6}}, torch::kDouble);
        const WeightedMaterialDefinition inner(base, WeightedMaterialParameters(ratios));
        auto block = std::make_shared<C3D4Definition>(std::vector<std::vector<int64_t>>{{0, 1, 2, 3}, {0, 1, 2, 4}});
        block->add_material(base, "substrate", std::vector<int64_t>{0});
        block->add_material(WeightedMaterialDefinition(inner, WeightedMaterialParameters(scalar(.5))), "coating",
                            std::vector<int64_t>{1});
        const auto nodes =
            torch::tensor({{0., 0., 0.}, {1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}, {0., 0., 2.}}, torch::kDouble);
        const auto assembly = test::mesh_assembly(test::solid_mesh(nodes, block));
        const auto &element = dynamic_cast<const C3D4 &>(assembly->get_part("part").get_element("block"));
        const auto &outer = dynamic_cast<const WeightedMaterial &>(element.get_material("coating"));
        const auto &layer = dynamic_cast<const WeightedMaterial &>(outer.get_material());
        const auto &law = layer.get_material();
        TORCH_CHECK(layer.get_parent().lock().get() == &element);
        TORCH_CHECK(law.get_parent().lock().get() == &element);

        assembly->prepare();
        TORCH_CHECK(&outer.get_material() == &layer);
        TORCH_CHECK(&layer.get_material() == &law);
        TORCH_CHECK(torch::equal(layer.get_material_ratio(), ratios.slice(0, 1)));
        TORCH_CHECK(torch::allclose(layer.get_volume_fraction(ratios), scalar(.6)));
        const auto F = (1.1 * torch::eye(3, torch::kDouble)).view({1, 1, 3, 3});
        const auto expected = .3 * law.strain_energy_density_C3(F);
        const auto shared = outer.shallow_copy(torch::kCPU);
        TORCH_CHECK(torch::allclose(shared->strain_energy_density_C3(F), expected));
    }

    /// Checks that the wrapper consistently scales the nonlinear material response.
    void check_hyperelastic()
    {
        const OgdenDefinition law(OgdenParameters(scalar(2.), scalar(1.7), scalar(10.)));
        const auto definition =
            std::make_shared<WeightedMaterialDefinition>(law, WeightedMaterialParameters(scalar(.35)));
        const auto assembly = test::mesh_assembly(test::material_mesh(definition));
        assembly->prepare();
        const auto &element = dynamic_cast<const C3D4 &>(assembly->get_part("part").get_element("block"));
        const auto &material = dynamic_cast<const WeightedMaterial &>(element.get_material());
        const auto &base = material.get_material();
        const auto F = torch::tensor({{1.1, .2, .0}, {.0, .95, .1}, {.0, .0, 1.}}, torch::kDouble).view({1, 1, 3, 3});
        TORCH_CHECK(torch::allclose(material.strain_energy_density_C3(F), .35 * base.strain_energy_density_C3(F)));
        const auto [stress, tangent] = base.material_Constitutive_C3(F, true);
        const auto [weighted_stress, weighted_tangent] = material.material_Constitutive_C3(F, true);
        TORCH_CHECK(torch::allclose(weighted_stress, .35 * stress));
        TORCH_CHECK(torch::allclose(weighted_tangent, .35 * tangent));
        TORCH_CHECK(!material.material_Constitutive_C3(F, false).second.defined());
    }
}

/// Runs weighted material response, gradient and archive checks.
int main()
{
    check_hyperelastic();
    check_nested_archive();
    check_nested_material();
    const auto ones = torch::ones({3, 8}, torch::kDouble);
    const auto design = ones.clone();
    design[2][3] = .25;
    design.requires_grad_(true);
    const auto reference = test::mesh_assembly(mesh());
    reference->prepare();
    const auto &base = solid(*reference);
    const auto assembly = test::mesh_assembly(mesh(design));
    const auto &element = solid(*assembly);
    const auto &field = dynamic_cast<const WeightedMaterial &>(element.get_material("matrix"));
    TORCH_CHECK(field.get_parameters().m_material_ratio.requires_grad());
    TORCH_CHECK(field.get_parent().lock().get() == &element);
    assembly->prepare();
    const auto snapshot = std::dynamic_pointer_cast<const WeightedMaterial>(field.shallow_copy(torch::kCPU));
    TORCH_CHECK(&element.get_material("matrix") == &field);
    TORCH_CHECK(field.get_material().get_parent().lock().get() == &element);
    TORCH_CHECK(field.get_material().get_device() == element.get_device());
    const auto rows = torch::tensor({0, 2}, torch::kLong);
    TORCH_CHECK(torch::equal(snapshot->get_material_ratio(), design.index_select(0, rows)));
    const auto volume = field.get_volume_fraction(design);
    TORCH_CHECK(torch::allclose(volume, scalar(1. - .75 / 9.)));
    const auto gradient = torch::autograd::grad({volume}, {design}, {}, true).front();
    TORCH_CHECK(torch::allclose(gradient, (ones * torch::tensor({1., 0., 8.}, ones.options()).view({3, 1})) / 72.));
    const auto u = (.03 * torch::arange(72, torch::kDouble).cos()).requires_grad_(true);
    const auto ratio = (1. + design) / 2.;
    const auto energy = base.get_strain_energy_density(u) * ratio;
    TORCH_CHECK(torch::allclose(element.get_strain_energy_density(u), energy));
    TORCH_CHECK(
        torch::allclose(element.get_first_piola_stress(u), base.get_first_piola_stress(u) * ratio.view({3, 8, 1, 1})));
    const auto expected = (energy * base.get_weights()).sum();
    TORCH_CHECK(torch::allclose(element.get_potential_energy(u), expected));
    const auto force = torch::autograd::grad({expected}, {u}, {}, true, true).front();
    const auto direction = u.detach().sin();
    const auto action = torch::autograd::grad({force.dot(direction)}, {u}).front();
    const auto response = element.get_force_and_tangent(u);
    TORCH_CHECK(torch::allclose(response.m_force.m_values, force, 1.e-10, 1.e-12));
    TORCH_CHECK(torch::allclose(element.get_force(u).m_values, force, 1.e-10, 1.e-12));
    const auto actual = torch::zeros_like(u).index_add(
        0, response.m_indices[0], response.m_values * direction.index_select(0, response.m_indices[1]));
    TORCH_CHECK(torch::allclose(actual, action, 1.e-10, 1.e-12));

    for (const double weight : {0., .5, 1.})
    {
        const auto uniform = test::mesh_assembly(mesh(scalar(weight)));
        uniform->prepare();
        const auto factor = torch::tensor({(1. + weight) / 2., 1., (1. + weight) / 2.}, ones.options());
        TORCH_CHECK(torch::allclose(solid(*uniform).get_strain_energy_density(u),
                                    base.get_strain_energy_density(u) * factor.unsqueeze(1)));
    }
    TORCH_CHECK(torch::equal(snapshot->get_material_ratio(), design.index_select(0, rows)));
    const auto cubic = test::mesh_assembly(mesh(design.pow(3)));
    cubic->prepare();
    const auto &cubic_field = dynamic_cast<const WeightedMaterial &>(solid(*cubic).get_material("matrix"));
    TORCH_CHECK(torch::allclose(cubic_field.get_material_ratio(), design.index_select(0, rows).pow(3)));
    TORCH_CHECK(torch::allclose(cubic_field.get_volume_fraction(design), volume));
    reject([&] { test::mesh_assembly(mesh(ones, true))->prepare(); }, "Empty");
    for (const auto &bad : {ones[0], ones.slice(1, 0, 7)})
    {
        reject([&] { test::mesh_assembly(mesh(bad))->prepare(); }, "Material ratio must be a floating scalar");
    }
    for (const auto &bad : {scalar(-.1), scalar(1.1), scalar(std::numeric_limits<double>::quiet_NaN())})
    {
        reject([&] { test::mesh_assembly(mesh(bad))->prepare(); }, "Material ratio must be in [0,1]");
    }
    // Editing the base law only changes new snapshots, and its graph survives the wrapper.
    const auto modulus = scalar(24.).requires_grad_(true);
    const auto edited = test::mesh_assembly(mesh(design.pow(3), false, modulus));
    edited->prepare();
    const auto weighted_energy = solid(*edited).get_potential_energy(u);
    const auto dE = torch::autograd::grad({weighted_energy}, {modulus}).front();
    TORCH_CHECK(dE.item<double>() > 0.);
    TORCH_CHECK(torch::equal(snapshot->get_material_ratio(), design.index_select(0, rows)));

    AssemblyDefinition def;
    def.add_part(mesh(design), "part");
    def.add_instance(InstanceDefinition("part"), "instance");
    archive::Writer output;
    def.serialize(output);
    archive::Reader input(output.m_data);
    const auto restored = AssemblyDefinition::deserialize(input);
    input.finish();
    TORCH_CHECK(restored);
    const auto &block = *restored->get_parts().at("part")->get_elements().at("block");
    const auto &matrix = dynamic_cast<const WeightedMaterialDefinition &>(*block.get_materials().at("matrix"));
    const auto &law = dynamic_cast<const LinearElasticDefinition &>(*matrix.m_material_def);
    TORCH_CHECK(torch::equal(law.m_parameters.m_E, scalar(12.)));
    TORCH_CHECK(torch::equal(law.m_parameters.m_nu, scalar(.25)));
    TORCH_CHECK(torch::equal(matrix.m_parameters.m_material_ratio, design));
    TORCH_CHECK(!matrix.m_parameters.m_material_ratio.requires_grad());
    const auto model = restored->create_component();
    model->initialize();
    model->prepare();
    const auto &weight = dynamic_cast<const WeightedMaterial &>(solid(*model).get_material("matrix"));
    TORCH_CHECK(torch::equal(weight.get_material_ratio(), design.index_select(0, rows)));
    output.m_data.at(output.m_data.find("WeightedMaterial")) = 'X';
    archive::Reader unknown(output.m_data);
    TORCH_CHECK(!AssemblyDefinition::deserialize(unknown));
    reject([&] { inp::FeaInp::from_controller(FEAController(def)); }, "Unsupported material in INP export");
}
