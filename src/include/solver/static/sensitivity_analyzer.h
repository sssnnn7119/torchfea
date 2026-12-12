#pragma once

#include "assembly/assembly.h"
#include "solver/static/result.h"

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace torchfea
{
    class FEAController;

    /// One converged work condition exposed to the objective during differentiation.
    struct StaticSensitivityState
    {
        AssemblyRuntime m_runtime; ///< Shared device geometry with independent target loads.
        torch::Tensor m_gc; ///< Reduced equilibrium displacement on the execution device.
        std::map<std::string, torch::Tensor> m_jacobian; ///< [GC, flattened parameter] by load name.
    };

    /// Static load Jacobians and adjoint derivatives at selected converged work conditions.
    class StaticSensitivityAnalyzer final
    {
    public:
        /// Borrows the controller to access its latest converged states. The controller must outlive the analyzer.
        ///
        /// @param[in] p_controller Owner supplying the current solved assembly and solver.
        explicit StaticSensitivityAnalyzer(const FEAController &p_controller) : m_controller(p_controller) {}

        /// Solves the linearized equilibrium equations for displacement derivatives with respect to load
        /// parameters.
        ///
        /// @param[in] p_steps Unique converged work-condition names.
        /// @param[in] p_loads Unique load names, empty to include all loads.
        /// @return Detached CPU matrices [GC, flattened parameter] keyed by step, then load.
        std::map<std::string, std::map<std::string, torch::Tensor>> get_jacobian(
            const std::vector<std::string> &p_steps, const std::vector<std::string> &p_loads = {}) const;

        /// Computes the design gradient of a scalar objective across the selected equilibria by adjoint solves.
        ///
        /// @param[in] p_steps Unique converged work-condition names.
        /// @param[in] p_design Floating design tensor at the solved point.
        /// @param[in] p_apply_design Assigns graph-connected parameters to the analysis assembly.
        /// @param[in] p_objective Scalar objective depending on at least one selected displacement GC.
        /// @return Detached CPU derivative with the shape and dtype of p_design.
        torch::Tensor get_sensitivity(
            const std::vector<std::string> &p_steps, const torch::Tensor &p_design,
            const std::function<void(Assembly &, const torch::Tensor &)> &p_apply_design,
            const std::function<torch::Tensor(const std::map<std::string, StaticSensitivityState> &)> &p_objective) const;

        /// Differentiates a scalar objective through both equilibrium and the requested load Jacobians.
        ///
        /// @param[in] p_steps Unique converged work-condition names.
        /// @param[in] p_loads Load Jacobians to expose to the objective, empty for displacement only.
        /// @param[in] p_design Floating design tensor at the solved point.
        /// @param[in] p_apply_design Assigns graph-connected parameters to the analysis assembly.
        /// @param[in] p_objective Scalar objective evaluated once over all selected states.
        /// @return Detached CPU derivative including direct, equilibrium and Jacobian contributions.
        torch::Tensor get_jacobian_sensitivity(
            const std::vector<std::string> &p_steps, const std::vector<std::string> &p_loads,
            const torch::Tensor &p_design,
            const std::function<void(Assembly &, const torch::Tensor &)> &p_apply_design,
            const std::function<torch::Tensor(const std::map<std::string, StaticSensitivityState> &)> &p_objective) const;

    private:
        const FEAController &m_controller; ///< Resolves the latest solver and assembly on each call.

        /// Checks that the selected steps converged on the current assembly revision and that the requested loads
        /// exist.
        ///
        /// @param[in] p_steps Requested work conditions.
        /// @param[in] p_loads Requested load names.
        /// @return Validated steps in request order, borrowed from the current solver.
        std::vector<const StaticResult *> _get_results(const std::vector<std::string> &p_steps,
                                                      const std::vector<std::string> &p_loads) const;
    };
} // namespace torchfea
