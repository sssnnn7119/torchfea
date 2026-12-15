#include "assembly_fixture.h"
#include "controller.h"
#include "inp/inp.h"
#include "serialization/archive.h"
#include "part/elements/materials/linear_elastic.h"
#include "topology/fskew_penalty.h"
#include "topology/weighted_material.h"

#include <torch/csrc/autograd/autograd.h>
#include <torch/cuda.h>

namespace
{
    using namespace torchfea;
    using namespace torchfea::topology;

    /// Verifies independent penalty terms and model snapshots across a definition edit.
    void check_energy_only()
    {
        const auto nodes = torch::cat({torch::zeros({1, 3}, torch::kDouble), torch::eye(3, torch::kDouble)});
        C3D4Definition block({{0, 1, 2, 3}});
        const FSkewPenaltyDefinition first(FSkewPenaltyParameters(torch::tensor(.25, torch::kDouble)));
        const auto name = block.add_energy(first);
        TORCH_CHECK(name == "FSkewPenalty_0");
        const auto second =
            std::make_shared<FSkewPenaltyDefinition>(FSkewPenaltyParameters(torch::tensor(.75, torch::kDouble)));
        block.add_energy(second, "second");
        PartDefinition part{PartParameters(nodes), 2};
        part.add_element(std::move(block), "block");
        AssemblyDefinition def;
        def.add_part(std::move(part), "part");
        def.add_instance(InstanceDefinition("part"), "i");
        const auto assembly = def.create_component();
        assembly->initialize();
        assembly->prepare();
        const auto &solid = dynamic_cast<const Element3D &>(assembly->get_part("part").get_element("block"));
        const auto local = assembly->shallow_copy(torch::kCPU, false);
        const auto snapshot = &dynamic_cast<const Element3D &>(local->get_part("part").get_element("block"));
        const auto &local_model = *snapshot;
        TORCH_CHECK(local_model.get_energy("second").get_parent().lock().get() == snapshot);
        const auto X = assembly->get_instance("i").get_nodes();
        const auto u = torch::zeros_like(X);
        u.select(1, 0).copy_(X.select(1, 1).square());
        const auto energy = local_model.get_potential_energy(u);
        TORCH_CHECK(torch::allclose(energy, torch::tensor(8. / 6., X.options())));
        TORCH_CHECK(local_model.get_first_piola_stress(u).abs().max().item<double>() == 0.);
        TORCH_CHECK(local_model.get_strain_energy_density(u).abs().max().item<double>() == 0.);
        const auto combined = local_model.get_force_and_tangent(u);
        TORCH_CHECK(torch::allclose(local_model.get_force(u).m_values, combined.m_force.m_values));
        second->m_parameters = FSkewPenaltyParameters(torch::tensor(0., torch::kDouble));
        const auto edited = def.create_component();
        edited->initialize();
        edited->prepare();
        const auto &rebuilt = dynamic_cast<const Element3D &>(edited->get_part("part").get_element("block"));
        TORCH_CHECK(rebuilt.get_energy("second").get_parent().lock().get() == &rebuilt);
        TORCH_CHECK(local_model.get_energy("second").get_parent().lock().get() == snapshot);
        TORCH_CHECK(torch::allclose(local_model.get_potential_energy(u), energy));
        TORCH_CHECK(torch::allclose(solid.get_potential_energy(u), energy));
        const auto single = rebuilt.get_force_and_tangent(u);
        TORCH_CHECK(torch::allclose(single.m_force.m_values, .25 * combined.m_force.m_values));
        TORCH_CHECK(torch::allclose(single.m_values, .25 * combined.m_values));
        archive::Writer output;
        assembly->get_definition().serialize(output);
        archive::Reader input(output.m_data);
        const auto definition = AssemblyDefinition::deserialize(input);
        input.finish();
        TORCH_CHECK(definition);
        const auto restored = definition->create_component();
        restored->initialize();
        restored->prepare();
        const auto &block_model = dynamic_cast<const Element3D &>(restored->get_part("part").get_element("block"));
        TORCH_CHECK(block_model.get_energy(name).get_parent().lock().get() == &block_model);
        TORCH_CHECK(torch::allclose(block_model.get_potential_energy(u), energy));
        const auto response = block_model.get_force_and_tangent(u);
        TORCH_CHECK(torch::allclose(response.m_force.m_values, combined.m_force.m_values));
        TORCH_CHECK(torch::allclose(response.m_values, combined.m_values));
        try
        {
            inp::FeaInp::from_controller(FEAController(def));
            TORCH_CHECK(false, "Unexpected energy export.");
        }
        catch (const c10::Error &error)
        {
            TORCH_CHECK(std::string(error.what()).find("element energies on block: block") != std::string::npos);
        }
    }

    /// Checks the stabilization energy, residual, tangent and design derivative.
    /// @param[in] p_device Device for the element copy.
    /// @param[in] p_order Displacement interpolation order.
    void check(const torch::Device p_device, const uint8_t p_order)
    {
        const auto nodes =
            torch::tensor({{0., 0., 0.}, {1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}, {0., 0., -1.}}, torch::kDouble);
        C3D4Definition block({{0, 1, 2, 3}, {0, 2, 1, 4}});
        const LinearElasticDefinition law(LinearElasticParameters(torch::tensor(10.), torch::tensor(.2)));
        const auto gamma = torch::tensor({{.2}, {.7}}, torch::kDouble);
        const auto stabilization = std::make_shared<FSkewPenaltyDefinition>(FSkewPenaltyParameters(gamma));
        block.add_energy(stabilization, "void");
        if (p_order == 2)
        {
            block.add_material(WeightedMaterialDefinition(law, WeightedMaterialParameters(gamma)), "law");
        }
        else
        {
            block.add_material(law, "law");
        }
        PartDefinition part{PartParameters(nodes), p_order};
        part.add_element(std::move(block), "block");
        AssemblyDefinition def;
        def.add_part(std::move(part), "part");
        def.add_instance(
            InstanceDefinition("part", InstanceParameters({}, torch::tensor({.2, -.1, .3}, torch::kDouble))), "i");
        const auto assembly = def.create_component();
        assembly->initialize();
        if (p_device.is_cpu() && p_order == 2)
        {
            assembly->prepare();
            const auto meta = assembly->shallow_copy(torch::kMeta);
            const auto &block = dynamic_cast<const Element3D &>(meta->get_part("part").get_element("block"));
            const auto &energy = dynamic_cast<const FSkewPenalty &>(block.get_energy("void"));
            const auto &law = dynamic_cast<const WeightedMaterial &>(block.get_material("law"));
            TORCH_CHECK(energy.get_penalty_factor().is_meta() && law.get_material_ratio().is_meta());
            TORCH_CHECK(energy.get_parent().lock().get() == &block);
            TORCH_CHECK(law.get_material().get_device().is_meta());
        }
        assembly->prepare();
        const auto &solid = dynamic_cast<const Element3D &>(assembly->get_part("part").get_element("block"));
        const auto &working = dynamic_cast<const FSkewPenalty &>(solid.get_energy("void"));
        const auto device = assembly->shallow_copy(p_device);
        const auto &placed = dynamic_cast<const Element3D &>(device->get_part("part").get_element("block"));
        const auto &penalty = dynamic_cast<const FSkewPenalty &>(placed.get_energy("void"));
        const auto indices = placed.m_force_indices;
        TORCH_CHECK(&placed.get_energy("void") == &penalty);
        TORCH_CHECK(working.get_parent().lock().get() == &solid);
        TORCH_CHECK(penalty.get_parent().lock().get() == &placed);
        const auto &instance = (*device).get_instance("i");
        const auto X = instance.get_shared_part()->m_nodes;
        const auto affine = X.matmul(torch::arange(9, X.options()).view({3, 3}).sin()) + .2;
        TORCH_CHECK(penalty.get_potential_energy(affine.flatten().index({indices})).item<double>() < 1.e-22);
        const auto d = torch::arange(X.numel(), X.options()).sin();
        const auto u = (.02 * torch::arange(X.numel(), X.options()).cos()).requires_grad_(true);
        const auto local = u.index({indices});
        const auto extra = penalty.get_potential_energy(local);
        const auto [f, K] = penalty.get_force_and_tangent(local);
        TORCH_CHECK(!penalty.get_force_and_tangent(local, false).second.defined());
        if (p_order == 1)
        {
            TORCH_CHECK(extra.item<double>() == 0. && f.abs().max().item<double>() == 0. &&
                        K.abs().max().item<double>() == 0.);
            return;
        }
        // u_x = y^2 has two nonzero skew components, +2 and -2, on each volume-1/6 tetrahedron.
        const auto quadratic = torch::zeros_like(X);
        quadratic.select(1, 0).copy_(X.select(1, 1).square());
        TORCH_CHECK(torch::allclose(penalty.get_potential_energy(quadratic.flatten().index({indices})).cpu(),
                                    8. * gamma.sum() / 6., 1.e-12, 1.e-12));
        TORCH_CHECK(extra.item<double>() > 1.e-6);
        TORCH_CHECK(
            torch::equal(dynamic_cast<const WeightedMaterial &>(placed.get_material("law")).get_material_ratio(),
                         gamma.to(p_device).expand({2, 4})));
        TORCH_CHECK(torch::allclose(K, K.permute({0, 2, 1, 4, 3}), 1.e-10, 1.e-12));
        const auto energy = instance.get_potential_energy(u);
        const auto force = torch::autograd::grad({energy}, {u}, {}, true, true).front();
        const auto action = torch::autograd::grad({force.dot(d)}, {u}).front();
        const auto response = instance.get_force_and_tangent(u);
        const auto assembled = torch::zeros_like(u).index_add(0, response.m_force.m_indices, response.m_force.m_values);
        const auto actual = torch::zeros_like(u).index_add(
            0, response.m_indices[0], response.m_values * d.index_select(0, response.m_indices[1]));
        TORCH_CHECK(torch::allclose(assembled, force, 1.e-10, 1.e-12));
        TORCH_CHECK(torch::allclose(actual, action, 1.e-10, 1.e-12));
        const auto evaluate = [&](const torch::Tensor &p_u)
        {
            const auto value = instance.get_force(p_u);
            return torch::zeros_like(p_u).index_add(0, value.m_indices, value.m_values);
        };
        constexpr double h = 1.e-6;
        TORCH_CHECK(torch::allclose(actual, (evaluate(u + h * d) - evaluate(u - h * d)) / (2 * h), 1.e-7, 1.e-8));

        // Zero-valued coefficients must retain the derivative with respect to the stabilization field.
        const auto zero = torch::zeros({2, 4}, torch::kDouble).requires_grad_(true);
        stabilization->m_parameters = FSkewPenaltyParameters(zero);
        const auto edited = def.create_component();
        edited->initialize();
        edited->prepare();
        const auto &updated = dynamic_cast<const Element3D &>(edited->get_part("part").get_element("block"));
        const auto value = updated.get_energy("void").get_potential_energy(local.cpu());
        const auto grad = torch::autograd::grad({value}, {zero}).front();
        TORCH_CHECK(value.item<double>() == 0. && torch::allclose((grad * gamma).sum(), extra.cpu()));
        const auto reject = [&](const torch::Tensor &p_input, const char *p_message)
        {
            stabilization->m_parameters = FSkewPenaltyParameters(p_input);
            try
            {
                const auto invalid = def.create_component();
                invalid->initialize();
                invalid->prepare();
            }
            catch (const c10::Error &error)
            {
                TORCH_CHECK(std::string(error.what()).find(p_message) != std::string::npos, error.what());
                return;
            }
            TORCH_CHECK(false, "Invalid penalty accepted.");
        };
        reject(-gamma, "nonnegative");
        // Both shapes would silently broadcast across the two elements.
        reject(zero[0], "floating scalar");
        reject(zero.slice(0, 0, 1), "floating scalar");
    }
}

/// Runs stabilization checks for all available devices.
int main()
{
    check_energy_only();
    check(torch::kCPU, 1);
    check(torch::kCPU, 2);
    if (torch::cuda::is_available())
    {
        check(torch::Device(torch::kCUDA, 0), 2);
    }
}
