#include "assembly_fixture.h"
#include "part/elements/materials/neo_hookean.h"

#include <torch/autograd.h>

#include <iostream>

namespace
{
    /// Compares analytical stress, tangent and parameter gradients with independent differentiation.
    ///
    /// @param[in] p_pointwise Whether to use distinct moduli for each element and quadrature point.
    void check_constitutive(const bool p_pointwise)
    {
        using namespace torchfea;
        const auto options = torch::TensorOptions().dtype(torch::kDouble);
        const auto mu = (p_pointwise ? torch::tensor({{.4, .5}, {.6, .7}}, options) : torch::tensor(.45, options))
                            .requires_grad_(true);
        const auto kappa = (p_pointwise ? torch::tensor({{4., 5.}, {6., 7.}}, options) : torch::tensor(4.5, options))
                               .requires_grad_(true);
        const NeoHookeanDefinition material_def{NeoHookeanParameters(mu, kappa)};
        const auto assembly =
            test::mesh_assembly(test::material_mesh(std::make_shared<NeoHookeanDefinition>(material_def)));
        auto &element = dynamic_cast<C3D4 &>(assembly->get_part("part").get_element("block"));
        auto &material = dynamic_cast<NeoHookean &>(element.get_material());
        TORCH_CHECK(!material.get_parameters().m_mu.requires_grad());
        material.set_parameters(material_def.m_parameters);
        assembly->prepare();
        auto prepared = material.get_mu();
        TORCH_CHECK(prepared.requires_grad());
        prepared.zero_();
        TORCH_CHECK(torch::equal(material.get_mu(), mu));
        const auto identity = torch::eye(3, options).expand({2, 2, 3, 3});
        TORCH_CHECK(material.strain_energy_density_C3(identity).abs().max().item<double>() < 1e-14);
        TORCH_CHECK(material.material_Constitutive_C3(identity, false).first.abs().max().item<double>() < 1e-14);
        const auto deformation =
            (identity + torch::arange(36, options).sin().reshape({2, 2, 3, 3}) * .08).requires_grad_(true);
        const auto energy = material.strain_energy_density_C3(deformation).sum();
        const auto stress = torch::autograd::grad({energy}, {deformation}, {}, true).front();
        const auto [analytical_stress, tangent] = material.material_Constitutive_C3(deformation, true);
        TORCH_CHECK(torch::allclose(stress, analytical_stress, 1e-10, 1e-12));
        TORCH_CHECK(!material.material_Constitutive_C3(deformation, false).second.defined());
        const auto direction = torch::arange(36, options).cos().reshape_as(deformation);
        constexpr double difference_step = 1e-6;
        const auto plus = material.material_Constitutive_C3(deformation + difference_step * direction, false).first;
        const auto minus = material.material_Constitutive_C3(deformation - difference_step * direction, false).first;
        const auto difference = (plus - minus) / (2 * difference_step);
        const auto action = torch::einsum("eqijkl,eqkl->eqij", {tangent, direction});
        TORCH_CHECK(torch::allclose(action, difference, 1e-7, 1e-9));
        TORCH_CHECK(torch::allclose(tangent, tangent.permute({0, 1, 4, 5, 2, 3}), 1e-10, 1e-12));
        const auto gradients = torch::autograd::grad({energy}, {mu, kappa}, {}, true);
        const auto determinant = deformation.det();
        auto shear_derivative = (deformation.square().sum({-2, -1}) * determinant.pow(-2. / 3.) - 3) / 2;
        auto bulk_derivative = (determinant - 1).square() / 2;
        if (!p_pointwise)
        {
            shear_derivative = shear_derivative.sum();
            bulk_derivative = bulk_derivative.sum();
        }
        TORCH_CHECK(torch::allclose(gradients[0], shear_derivative, 1e-10, 1e-12));
        TORCH_CHECK(torch::allclose(gradients[1], bulk_derivative, 1e-10, 1e-12));
        const auto snapshot = material.shallow_copy(torch::kCPU);
        material.set_parameters(NeoHookeanParameters(mu * 2, kappa * 2));
        TORCH_CHECK(torch::equal(material.get_kappa(), kappa));
        TORCH_CHECK(torch::allclose(material.strain_energy_density_C3(deformation).sum(), energy));
        assembly->prepare();
        TORCH_CHECK(torch::allclose(material.strain_energy_density_C3(deformation).sum(), energy * 2));
        TORCH_CHECK(torch::allclose(snapshot->strain_energy_density_C3(deformation).sum(), energy));
        auto query = material.get_parameters();
        query.m_mu.zero_();
        TORCH_CHECK(material.get_parameters().m_mu.gt(0).all().item<bool>());
    }
} // namespace

/// Verifies the migrated scalar and pointwise Neo-Hookean laws and prepared input isolation.
///
/// @return Zero after all constitutive and storage checks succeed.
int main()
{
    check_constitutive(false);
    check_constitutive(true);
    std::cout << "Neo-Hookean energy, stress, tangent and parameter gradients verified.\n";
}
