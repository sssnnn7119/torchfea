#include "torchfea/torchfea.h"

#include <torch/autograd.h>

#include <cmath>
#include <stdexcept>

namespace
{
    /// Retains a one-free-coordinate tetrahedron and the caller's upstream design graph.
    struct TestModel
    {
        /// Controller owning the model definition.
        torchfea::cpp::FEAController m_controller;
        /// Solver shared with the controller through the public C API.
        torchfea::cpp::StaticImplicitSolver m_solver;
        /// Live material reference retaining the supplied non-leaf parameter.
        torchfea::cpp::LinearElastic m_material;
        /// Original caller design leaf.
        torch::Tensor m_x;
        /// Non-leaf Young modulus, 1 + x squared.
        torch::Tensor m_d;
    };

    /// Creates a complete model without including or linking private kernel interfaces.
    ///
    /// @param[in] p_x Original caller design value.
    /// @param[in] p_requires_grad Whether to retain its upstream autograd graph.
    /// @return Shared model references and caller Tensors.
    TestModel make_model(const double p_x, const bool p_requires_grad)
    {
        using namespace torchfea::cpp;
        const auto x = torch::tensor(p_x, torch::kDouble).requires_grad_(p_requires_grad);
        const auto d = 1 + x.square();
        const Assembly assembly;
        const Part part(
            torch::tensor({{0., 0., 0.}, {1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}, torch::kDouble));
        const C3D4 element(torch::tensor({0}, torch::kLong), torch::tensor({{0, 1, 2, 3}}, torch::kLong));
        const LinearElastic material(d, torch::tensor(.25, torch::kDouble));
        element.set_materials(material, "elastic");
        part.add_element(element, "tet");
        part.add_node_set("base", torch::tensor({0, 1, 2}, torch::kLong));
        part.add_node_set("tip", torch::tensor({3}, torch::kLong));
        part.add_surface_set("top", {{torch::tensor({0}, torch::kLong), 2}});
        assembly.add_part(part, "solid");
        const auto zero = torch::zeros({3}, torch::kDouble);
        assembly.add_instance(Instance("solid", zero, zero), "instance");
        assembly.add_boundary(BoundaryCondition("instance", "base"), "base");
        assembly.add_boundary(BoundaryCondition("instance", "tip", {0, 1}), "guide");
        assembly.add_load(Pressure("instance", "top", .02), "pressure");
        StaticOptions options;
        options.m_tol_error = 1e-11;
        const StaticImplicitSolver solver(options);
        const FEAController controller;
        controller.set_assembly(assembly);
        controller.set_solver(solver);
        return {controller, solver, material, x, d};
    }

    /// Independently solves the physical model for a finite-difference objective.
    ///
    /// @param[in] p_x Upstream design value.
    /// @return Squared displacement plus the explicit material design term.
    double objective_value(const double p_x)
    {
        const auto model = make_model(p_x, false);
        const auto result = model.m_controller.solve();
        TORCH_CHECK(result.get_converged());
        return result.get_gc().square().sum().item<double>() + model.m_d.item<double>();
    }
}  // namespace

int main()
{
    using namespace torchfea::cpp;
    Runtime::set_default_dtype(TORCHFEA_FLOAT64);
    Runtime::set_num_threads(1);
    constexpr double step = 1e-5;
    const auto expected = (objective_value(.6 + step) - objective_value(.6 - step)) / (2 * step);
    {
        auto model = make_model(.6, true);
        TORCH_CHECK(model.m_material.get_e().is_same(model.m_d) && !model.m_d.is_leaf());
        const auto upstream = torch::autograd::grad({model.m_material.get_e()}, {model.m_x}, {}, true).at(0);
        TORCH_CHECK(std::abs(upstream.item<double>() - 1.2) < 1e-12);
        const auto result = model.m_controller.solve();
        const auto displacement = result.prepare_autograd();
        const auto gradients =
            model.m_solver.get_vjp(result, displacement.square().sum() + model.m_d, {model.m_x});
        TORCH_CHECK(gradients.size() == 1 && std::abs(gradients[0].item<double>() - expected) < 2e-6);
        const auto blocks = model.m_controller.get_assembly().gc_to_rgc(result.get_gc());
        TORCH_CHECK(torch::equal(model.m_controller.get_assembly().rgc_to_gc(blocks), result.get_gc()));
        const auto material = model.m_controller.get_assembly()
                                  .get_part("solid")
                                  .get_element("tet")
                                  .get_material("elastic")
                                  .as<LinearElastic>();
        TORCH_CHECK(material.get_e().is_same(model.m_d));
        auto retained = model.m_controller;
        model.m_controller.close();
        TORCH_CHECK(!model.m_controller.is_open() && retained.get_model_hash() == result.get_model_hash());
        bool rejected = false;
        try
        {
            model.m_controller.get_assembly();
        }
        catch (const Error &error)
        {
            rejected = error.status() == TORCHFEA_INVALID_ARGUMENT;
        }
        TORCH_CHECK(rejected);
    }
    {
        const auto model = make_model(.6, false);
        const auto result = model.m_controller.solve();
        torch::Tensor local;
        const auto apply = [&](Assembly &p_assembly, const torch::Tensor &p_leaf)
        {
            (void)p_assembly;
            local = p_leaf;
            model.m_material.set_e(1 + p_leaf.square());
        };
        const auto objective = [&](StaticResult &p_result, Assembly &p_assembly)
        {
            (void)p_assembly;
            return p_result.get_gc().square().sum() + 1 + local.square();
        };
        const auto gradient = model.m_solver.get_sensitivity(result, model.m_x, apply, objective);
        TORCH_CHECK(std::abs(gradient.item<double>() - expected) < 2e-6);
    }
    {
        const auto model = make_model(.6, false);
        const auto result = model.m_controller.solve();
        const auto apply = [](Assembly &p_assembly, const torch::Tensor &p_leaf)
        {
            (void)p_assembly;
            (void)p_leaf;
            throw std::domain_error("original callback failure");
        };
        const auto objective = [](StaticResult &p_result, Assembly &p_assembly)
        {
            (void)p_assembly;
            return p_result.get_gc().sum();
        };
        bool preserved = false;
        try
        {
            model.m_solver.get_sensitivity(result, model.m_x, apply, objective);
        }
        catch (const std::domain_error &error)
        {
            preserved = std::string(error.what()) == "original callback failure";
        }
        TORCH_CHECK(preserved);
    }
    return 0;
}
