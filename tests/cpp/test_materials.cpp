#include "model/elements/materials/materials.h"

#include <torch/autograd.h>

#include <vector>

namespace
{
    /// Checks the material response in the tensor ordering used by Element3D.
    void check_material(const torchfea::MaterialsBase &p_material, const torch::Tensor &p_F)
    {
        const auto [s, C] = p_material.material_Constitutive_C3(p_F);
        const auto J = p_F.det();
        const auto Jneg = J.pow(-2.0 / 3.0);
        const auto invF = p_F.inverse();
        const auto I1 = p_F.pow(2).sum({-1, -2}) * Jneg;
        const auto [s_cached, C_cached] = p_material.material_Constitutive_C3(p_F, J, Jneg, invF, I1);
        TORCH_CHECK(torch::allclose(s_cached, s));
        TORCH_CHECK(torch::allclose(C_cached, C));
        TORCH_CHECK(C.sizes() == at::IntArrayRef({2, 3, 3, 3, 3, 3}));

        const auto F = p_F.clone().requires_grad_(true);
        const auto W = p_material.strain_energy_density_C3(F);
        const auto P = torch::autograd::grad({W.sum()}, {F})[0];
        TORCH_CHECK(torch::allclose(P.transpose(-1, -2), s, 1e-8, 1e-10));

        const double epsilon = 1e-6;
        for (int k = 0; k < 3; ++k)
        {
            for (int l = 0; l < 3; ++l)
            {
                auto perturbation = torch::zeros_like(p_F);
                perturbation.select(-2, k).select(-1, l).fill_(epsilon);
                const auto stress_plus = p_material.material_Constitutive_C3(p_F + perturbation).first;
                const auto stress_minus = p_material.material_Constitutive_C3(p_F - perturbation).first;
                TORCH_CHECK(torch::allclose(C.select(-2, k).select(-1, l),
                                            (stress_plus - stress_minus) / (2 * epsilon), 1e-5, 1e-7));
            }
        }
    }
}

/// Compares constitutive tangents, differentiable parameters and the original material factory.
int main()
{
    c10::set_default_dtype(c10::scalarTypeToTypeMeta(at::kDouble));
    const auto F = torch::tensor({{1.08, 0.03, 0.0}, {0.0, 0.96, 0.02}, {0.0, 0.0, 1.04}}, at::kDouble)
                       .expand({2, 3, 3, 3}).clone();
    const auto I = torch::eye(3, F.options()).reshape({1, 1, 3, 3});
    std::vector<std::shared_ptr<torchfea::MaterialsBase>> models{
        torchfea::initialize_materials(1, torch::tensor({{0.6, 4.5}}, F.options())),
        torchfea::initialize_materials(2, torch::tensor({{1.7, 0.33}}, F.options())),
        std::make_shared<torchfea::NeoHookeanLnJ>(torch::tensor(0.6, F.options()), torch::tensor(4.5, F.options())),
        std::make_shared<torchfea::MooneyRivlin>(0.2, 0.1, 4.5),
        std::make_shared<torchfea::Yeoh>(0.3, 0.01, 0.001, 4.5),
        std::make_shared<torchfea::Gent>(0.6, 20., 4.5),
        std::make_shared<torchfea::ArrudaBoyce>(0.6, 20., 4.5),
        std::make_shared<torchfea::Ogden>(torch::tensor({0.3, 0.1}, F.options()), torch::tensor({2., 5.}, F.options()), 4.5),
    };
    for (const auto &material : models)
    {
        const auto W0 = material->strain_energy_density_C3(I);
        const auto [s0, C0] = material->material_Constitutive_C3(I);
        TORCH_CHECK(torch::allclose(W0, torch::zeros_like(W0)));
        TORCH_CHECK(torch::allclose(s0, torch::zeros_like(s0)));
        TORCH_CHECK(torch::isfinite(C0).all().item<bool>());
        check_material(*material, F);
    }

    const auto x = torch::tensor({0.25, 0.5, 0.75}, F.options()).requires_grad_(true);
    const auto c10 = x.square();
    const torchfea::MooneyRivlin material(c10, 0., 4.5);
    const auto W = material.strain_energy_density_C3(F);
    const auto grad = torch::autograd::grad({W.sum()}, {x})[0];
    const auto I1bar = F.square().sum({-1, -2}) * F.det().pow(-2.0 / 3.0);
    TORCH_CHECK(torch::allclose(grad, 2 * x * (I1bar - 3).sum(0)));

    torchfea::NeoHookean neo(0.6, 4.5);
    TORCH_CHECK(neo.get_mu().scalar_type() == at::kFloat);
    neo.set_mu(c10);
    TORCH_CHECK(neo.get_mu().is_same(c10));
}
