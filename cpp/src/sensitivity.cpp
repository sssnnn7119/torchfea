#include "torchfea/static_implicit_solver.h"

#include "torchfea/assembly.h"
#include "torchfea/static_result.h"

#include <exception>

namespace
{
    /// Retains synchronous callbacks and the original exception until the C boundary returns.
    struct SensitivityContext
    {
        /// Maps the local design leaf to the live model.
        const std::function<void(torchfea::cpp::Assembly &, const torch::Tensor &)> &m_apply;
        /// Computes one scalar from all requested states and the live assembly.
        const std::function<torch::Tensor(const std::vector<torchfea::cpp::StaticResult> &,
                                          torchfea::cpp::Assembly &)> &m_objective;
        /// Original C++ or Python callback exception, rethrown outside the C ABI.
        std::exception_ptr m_exception;
    };

    /// Applies a local design Tensor without allowing an exception to cross the C ABI.
    ///
    /// @param[in] p_assembly Borrowed assembly from the C API.
    /// @param[in] p_design_vars Borrowed live local differentiation leaf.
    /// @param[in,out] p_user_data Synchronous SensitivityContext.
    /// @return Success, or callback failure with its exception retained in the context.
    torchfea_status apply_design(torchfea_handle_assembly *p_assembly,
                                 const torchfea_handle_tensor *p_design_vars,
                                 void *p_user_data) noexcept
    {
        auto &context = *static_cast<SensitivityContext *>(p_user_data);
        try
        {
            auto assembly = torchfea::cpp::Assembly::retain(p_assembly);
            context.m_apply(assembly, torchfea::cpp::detail::tensor(p_design_vars));
            return TORCHFEA_OK;
        }
        catch (...)
        {
            context.m_exception = std::current_exception();
            return TORCHFEA_CALLBACK_ERROR;
        }
    }

    /// Transfers one owned live scalar Tensor to the C API objective slot.
    ///
    /// @param[in] p_results Borrowed equilibrium states in caller order.
    /// @param[in] p_result_count Number of equilibrium states.
    /// @param[in] p_assembly Borrowed live assembly.
    /// @param[in,out] p_user_data Synchronous SensitivityContext.
    /// @param[out] p_out_objective Owned scalar Tensor transferred to the C API.
    /// @return Success, or callback failure with its exception retained in the context.
    torchfea_status compute_objective(torchfea_handle_static_result *const *p_results,
                                      const size_t p_result_count,
                                      torchfea_handle_assembly *p_assembly,
                                      void *p_user_data,
                                      torchfea_handle_tensor **p_out_objective) noexcept
    {
        auto &context = *static_cast<SensitivityContext *>(p_user_data);
        *p_out_objective = nullptr;
        try
        {
            auto assembly = torchfea::cpp::Assembly::retain(p_assembly);
            std::vector<torchfea::cpp::StaticResult> results;
            results.reserve(p_result_count);
            for (size_t result_index = 0; result_index < p_result_count; ++result_index)
            {
                results.push_back(torchfea::cpp::StaticResult::retain(p_results[result_index]));
            }
            torchfea::cpp::detail::TensorArgument objective(context.m_objective(results, assembly));
            *p_out_objective = objective.release();
            return TORCHFEA_OK;
        }
        catch (...)
        {
            context.m_exception = std::current_exception();
            return TORCHFEA_CALLBACK_ERROR;
        }
    }

    /// Converts the C boundary outcome while preserving the original callback exception.
    ///
    /// @param[in] p_status C API sensitivity status.
    /// @param[in] p_context Callbacks and any retained original exception.
    void check_sensitivity(const torchfea_status p_status, const SensitivityContext &p_context)
    {
        if (p_context.m_exception)
        {
            std::rethrow_exception(p_context.m_exception);
        }
        torchfea::cpp::detail::check(p_status);
    }
}  // namespace

namespace torchfea::cpp
{
    torch::Tensor StaticImplicitSolver::get_sensitivity(
        const StaticResult &p_result,
        const torch::Tensor &p_design_vars,
        const std::function<void(Assembly &, const torch::Tensor &)> &p_apply,
        const std::function<torch::Tensor(StaticResult &, Assembly &)> &p_objective) const
    {
        const std::function<torch::Tensor(const std::vector<StaticResult> &, Assembly &)> objective =
            [&](const std::vector<StaticResult> &p_results, Assembly &p_assembly)
        {
            auto result = p_results.front();
            return p_objective(result, p_assembly);
        };
        SensitivityContext context{p_apply, objective, {}};
        const detail::TensorArgument design(p_design_vars);
        detail::TensorOutput gradient;
        check_sensitivity(torchfea_function_StaticImplicitSolver_get_sensitivity(this->native_handle(),
                                                                                 p_result.native_handle(),
                                                                                 design.get(),
                                                                                 apply_design,
                                                                                 compute_objective,
                                                                                 &context,
                                                                                 gradient.address()),
                          context);
        return gradient.value();
    }

    torch::Tensor StaticImplicitSolver::get_jacobian_sensitivity(
        const StaticResult &p_result,
        const torch::Tensor &p_design_vars,
        const std::vector<std::string> &p_load_names,
        const std::function<void(Assembly &, const torch::Tensor &)> &p_apply,
        const std::function<torch::Tensor(StaticResult &, Assembly &)> &p_objective) const
    {
        const std::function<torch::Tensor(const std::vector<StaticResult> &, Assembly &)> objective =
            [&](const std::vector<StaticResult> &p_results, Assembly &p_assembly)
        {
            auto result = p_results.front();
            return p_objective(result, p_assembly);
        };
        SensitivityContext context{p_apply, objective, {}};
        const detail::TensorArgument design(p_design_vars);
        const auto names = detail::strings(p_load_names);
        detail::TensorOutput gradient;
        check_sensitivity(
            torchfea_function_StaticImplicitSolver_get_jacobian_sensitivity(this->native_handle(),
                                                                            p_result.native_handle(),
                                                                            design.get(),
                                                                            names.data(),
                                                                            names.size(),
                                                                            apply_design,
                                                                            compute_objective,
                                                                            &context,
                                                                            gradient.address()),
            context);
        return gradient.value();
    }

    torch::Tensor StaticImplicitSolver::get_jacobian_sensitivity_multistep(
        const std::vector<StaticResult> &p_results,
        const torch::Tensor &p_design_vars,
        const std::vector<std::string> &p_load_names,
        const std::function<void(Assembly &, const torch::Tensor &)> &p_apply,
        const std::function<torch::Tensor(const std::vector<StaticResult> &, Assembly &)> &p_objective) const
    {
        SensitivityContext context{p_apply, p_objective, {}};
        const detail::TensorArgument design(p_design_vars);
        const auto names = detail::strings(p_load_names);
        std::vector<const torchfea_handle_static_result *> results;
        results.reserve(p_results.size());
        for (const auto &result : p_results)
        {
            results.push_back(result.native_handle());
        }
        detail::TensorOutput gradient;
        check_sensitivity(
            torchfea_function_StaticImplicitSolver_get_jacobian_sensitivity_multistep(this->native_handle(),
                                                                                      results.data(),
                                                                                      results.size(),
                                                                                      design.get(),
                                                                                      names.data(),
                                                                                      names.size(),
                                                                                      apply_design,
                                                                                      compute_objective,
                                                                                      &context,
                                                                                      gradient.address()),
            context);
        return gradient.value();
    }
}  // namespace torchfea::cpp
