#include "torchfea.h"

#include "model/assembly.h"
#include "model/loads/base.h"

#include <torch/autograd.h>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace
{
    /// Adds the one-coordinate equilibrium d*u + u^3 = p used by the ABI acceptance test.
    class CubicLoad : public torchfea::BaseLoad
    {
    public:
        /// Stores a live non-leaf stiffness parameter and a fixed scalar force.
        ///
        /// @param[in] p_d Differentiable scalar stiffness parameter.
        /// @param[in] p_force Fixed applied force.
        CubicLoad(const torch::Tensor &p_d, const double p_force)
        {
            this->m_RGC_requirements = {1};
            this->m_parameters = torch::stack({p_d, torch::scalar_tensor(p_force, p_d.options())});
        }
        /// Keeps the single allocated coordinate active.
        ///
        /// @param[in,out] p_masks Full-coordinate activity masks.
        /// @return Updated masks.
        std::vector<torch::Tensor> &set_required_DoFs(std::vector<torch::Tensor> &p_masks) const override
        {
            p_masks.at(this->m_RGC_index).fill_(true);
            return p_masks;
        }

    private:
        /// Supplies the negative restoring force and its derivative in the external-load convention.
        ///
        /// @param[in] p_rgc Coordinate blocks in assembly order.
        /// @param[in] p_only_force Omit tangent entries when true.
        /// @return Global force indices/values and optionally tangent COO entries.
        std::vector<torch::Tensor> _get_stiffness(const std::vector<torch::Tensor> &p_rgc,
                                                  const bool p_only_force) const override
        {
            const auto u = p_rgc.at(this->m_RGC_index).reshape({});
            const auto force = (this->m_parameters[1] - this->m_parameters[0] * u - u.pow(3)).reshape({1});
            const auto indices = torch::tensor({this->m_index_start}, torch::kLong);
            if (p_only_force)
            {
                return {indices, force};
            }
            const auto tangent = (-this->m_parameters[0] - 3 * u.square()).reshape({1});
            return {indices, force, torch::stack({indices, indices}), tangent};
        }
        /// Supplies the external potential whose negative is the equilibrium energy.
        ///
        /// @param[in] p_rgc Coordinate blocks in assembly order.
        /// @return Scalar potential.
        torch::Tensor _get_potential_energy(const std::vector<torch::Tensor> &p_rgc) const override
        {
            const auto u = p_rgc.at(this->m_RGC_index).reshape({});
            return this->m_parameters[1] * u - .5 * this->m_parameters[0] * u.square() - .25 * u.pow(4);
        }
    };

    /// Turns a failed C boundary call into a test failure with its diagnostic.
    ///
    /// @param[in] p_status Status returned by the C API.
    void check(const torchfea_status p_status)
    {
        if (p_status != TORCHFEA_OK)
        {
            throw std::runtime_error(torchfea_function_Runtime_get_last_error());
        }
    }

    /// Imports a native Tensor while preserving the caller graph.
    ///
    /// @param[in] p_tensor Native live Tensor.
    /// @return Owned C handle.
    torchfea_handle_tensor *wrap(const torch::Tensor &p_tensor)
    {
        torchfea_handle_tensor *result = nullptr;
        check(torchfea_function_Tensor_from_libtorch(&p_tensor, &result));
        return result;
    }

    /// Exports a live Tensor to the same LibTorch runtime.
    ///
    /// @param[in] p_tensor C Tensor handle.
    /// @return Retained native Tensor.
    torch::Tensor unwrap(const torchfea_handle_tensor *p_tensor)
    {
        torch::Tensor result;
        check(torchfea_function_Tensor_to_libtorch(p_tensor, &result));
        return result;
    }

    /// Solves a fresh nonlinear equilibrium in the calling code for a finite difference.
    ///
    /// @param[in] p_x Upstream design value.
    /// @return u squared plus d at fixed force 0.7.
    double finite_objective(const double p_x)
    {
        const auto d = 1. + p_x * p_x;
        double u = .3;
        for (int iteration = 0; iteration < 15; ++iteration)
        {
            u -= (d * u + u * u * u - .7) / (d + 3 * u * u);
        }
        return u * u + d;
    }
}  // namespace

int main()
{
    c10::set_default_dtype(c10::scalarTypeToTypeMeta(at::kDouble));
    check(torchfea_function_Runtime_set_num_threads(1));
    const auto x = torch::scalar_tensor(.6).requires_grad_(true);
    const auto d = 1 + x.square();
    const auto x_handle = wrap(x);
    const auto d_handle = wrap(d);
    TORCH_CHECK(!unwrap(d_handle).is_leaf() && unwrap(d_handle).is_same(d));

    const std::shared_ptr<torchfea::Serializable> load =
        std::make_shared<CubicLoad>(torch::scalar_tensor(1.), .7);
    torchfea_handle_base_load *load_handle = nullptr;
    torchfea_handle_assembly *assembly = nullptr;
    torchfea_handle_fea_controller *controller = nullptr;
    torchfea_handle_static_implicit_solver *solver = nullptr;
    torchfea_handle_static_result *result = nullptr;
    torchfea_handle_tensor *u_handle = nullptr;
    torchfea_handle_tensor *loss_handle = nullptr;
    torchfea_options_static options;
    check(torchfea_function_Serializable_from_native(&load, &load_handle));
    const auto parameter_handle = wrap(torch::stack({unwrap(d_handle), torch::scalar_tensor(.7)}));
    check(torchfea_function_BaseLoad_set_parameters(load_handle, parameter_handle));
    check(torchfea_destroy_tensor(parameter_handle));
    check(torchfea_create_assembly(nullptr, &assembly));
    check(torchfea_function_Assembly_add_load(assembly, load_handle, "cubic"));
    check(torchfea_create_fea_controller(&controller));
    check(torchfea_function_FEAController_set_assembly(controller, assembly));
    check(torchfea_options_static_default(&options));
    options.m_tol_error = 1e-12;
    check(torchfea_create_static_implicit_solver(&options, &solver));
    check(torchfea_function_FEAController_set_solver(controller, solver));
    check(torchfea_function_Assembly_initialize(assembly));
    check(torchfea_function_StaticImplicitSolver_initialize(solver, assembly));
    check(torchfea_function_StaticImplicitSolver_solve(solver, nullptr, 0, &result));
    {
        // One assembly supplies the layout, while each solver retains its own analysis state.
        torchfea_handle_static_implicit_solver *other_solver = nullptr;
        torchfea_handle_static_result *other_result = nullptr;
        torchfea_handle_tensor *initial_gc = nullptr;
        torchfea_handle_tensor *other_gc = nullptr;
        torchfea_handle_tensor *other_rgc = nullptr;
        torchfea_handle_tensor *retained_gc = nullptr;
        size_t block_count = 0;
        options.m_maximum_iteration = 0;
        options.m_maximum_cutbacks = 0;
        check(torchfea_create_static_implicit_solver(&options, &other_solver));
        TORCH_CHECK(torchfea_function_BaseSolver_get_gc(other_solver, &other_gc) ==
                    TORCHFEA_INVALID_ARGUMENT);
        TORCH_CHECK(other_gc == nullptr);
        check(torchfea_function_BaseSolver_get_gc(solver, &retained_gc));
        const auto retained = unwrap(retained_gc).clone();
        check(torchfea_function_StaticImplicitSolver_initialize(other_solver, assembly));
        check(torchfea_function_BaseSolver_get_gc(other_solver, &initial_gc));
        TORCH_CHECK(unwrap(initial_gc).abs().max().item<double>() == 0.);
        const auto warm_start = wrap(torch::tensor({.2}));
        check(torchfea_function_StaticImplicitSolver_solve(other_solver, warm_start, 0, &other_result));
        check(torchfea_function_BaseSolver_get_gc(other_solver, &other_gc));
        check(torchfea_function_BaseSolver_get_rgc_count(other_solver, &block_count));
        TORCH_CHECK(block_count == 1);
        check(torchfea_function_BaseSolver_get_rgc(other_solver, 0, &other_rgc));
        TORCH_CHECK(std::abs(unwrap(other_gc).item<double>() - .2) < 1e-14);
        TORCH_CHECK(torch::equal(unwrap(other_gc), unwrap(other_rgc)));
        check(torchfea_destroy_tensor(other_gc));
        check(torchfea_destroy_static_result(other_result));
        other_gc = nullptr;
        other_result = nullptr;
        check(torchfea_function_StaticImplicitSolver_solve(other_solver, nullptr, 0, &other_result));
        check(torchfea_function_BaseSolver_get_gc(other_solver, &other_gc));
        TORCH_CHECK(std::abs(unwrap(other_gc).item<double>() - .2) < 1e-14);
        check(torchfea_destroy_tensor(other_gc));
        other_gc = nullptr;
        check(torchfea_function_BaseSolver_get_gc(solver, &other_gc));
        TORCH_CHECK(torch::equal(unwrap(other_gc), retained));
        check(torchfea_destroy_tensor(other_gc));
        check(torchfea_destroy_tensor(retained_gc));
        check(torchfea_destroy_tensor(other_rgc));
        check(torchfea_destroy_tensor(warm_start));
        check(torchfea_destroy_tensor(initial_gc));
        check(torchfea_destroy_static_result(other_result));
        check(torchfea_destroy_static_implicit_solver(other_solver));
    }
    check(torchfea_function_StaticResult_prepare_autograd(result, &u_handle));
    const auto u = unwrap(u_handle);
    const auto objective = u.square().sum() + unwrap(d_handle);
    loss_handle = wrap(objective);

    const torchfea_handle_tensor *inputs[] = {x_handle, d_handle};
    torchfea_handle_tensor *gradients[] = {nullptr, nullptr};
    check(torchfea_function_StaticImplicitSolver_get_vjp(
        solver, result, loss_handle, inputs, 2, 1, 1, gradients));
    const auto u_value = u.item<double>();
    const auto d_value = d.item<double>();
    const auto expected_d = 1 - 2 * u_value * u_value / (d_value + 3 * u_value * u_value);
    const auto expected_x = 2 * x.item<double>() * expected_d;
    const auto gradient_x = unwrap(gradients[0]).item<double>();
    TORCH_CHECK(std::abs(gradient_x - expected_x) < 1e-10);
    TORCH_CHECK(std::abs(unwrap(gradients[1]).item<double>() - expected_d) < 1e-10);
    constexpr double step = 1e-5;
    const auto difference = (finite_objective(.6 + step) - finite_objective(.6 - step)) / (2 * step);
    TORCH_CHECK(std::abs(gradient_x - difference) < 1e-9);

    // An independent binding can propagate the boundary gradient as an upstream VJP seed.
    torchfea_handle_tensor *upstream = nullptr;
    check(torchfea_function_Tensor_grad(d_handle, x_handle, gradients[1], 1, 0, &upstream));
    TORCH_CHECK(std::abs(unwrap(upstream).item<double>() - expected_x) < 1e-10);
    // A rejected higher-order request clears all outputs and does not consume the graph.
    torchfea_handle_tensor *rejected[] = {reinterpret_cast<torchfea_handle_tensor *>(1)};
    TORCH_CHECK(torchfea_function_StaticImplicitSolver_get_vjp(
                    solver, result, loss_handle, inputs, 1, 1, 2, rejected) == TORCHFEA_UNSUPPORTED);
    TORCH_CHECK(rejected[0] == nullptr);
    check(torchfea_function_StaticImplicitSolver_get_vjp(
        solver, result, loss_handle, inputs, 1, 0, 1, rejected));
    TORCH_CHECK(std::abs(unwrap(rejected[0]).item<double>() - expected_x) < 1e-10);

    // Errors stay local to a thread, including diagnostics produced by nested calls.
    TORCH_CHECK(torchfea_function_Assembly_initialize(nullptr) == TORCHFEA_INVALID_ARGUMENT);
    const std::string main_error = torchfea_function_Runtime_get_last_error();
    std::thread other(
        []
        {
            TORCH_CHECK(std::string(torchfea_function_Runtime_get_last_error()).empty());
            torchfea_handle_tensor *bad = nullptr;
            TORCH_CHECK(torchfea_function_Tensor_clone(nullptr, &bad) == TORCHFEA_INVALID_ARGUMENT);
            TORCH_CHECK(!std::string(torchfea_function_Runtime_get_last_error()).empty());
            check(torchfea_destroy_tensor(nullptr));
        });
    other.join();
    TORCH_CHECK(main_error == torchfea_function_Runtime_get_last_error());

    check(torchfea_destroy_tensor(rejected[0]));
    check(torchfea_destroy_tensor(upstream));
    check(torchfea_destroy_tensor(gradients[0]));
    check(torchfea_destroy_tensor(gradients[1]));
    check(torchfea_destroy_tensor(loss_handle));
    check(torchfea_destroy_tensor(u_handle));
    check(torchfea_destroy_tensor(x_handle));
    check(torchfea_destroy_tensor(d_handle));
    check(torchfea_destroy_static_result(result));
    check(torchfea_destroy_serializable(load_handle));
    check(torchfea_destroy_assembly(assembly));
    check(torchfea_destroy_static_implicit_solver(solver));
    check(torchfea_destroy_fea_controller(controller));
    return 0;
}
