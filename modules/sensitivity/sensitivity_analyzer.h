#pragma once

#include "assembly/assembly.h"
#include "solver/static/result.h"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace torchfea
{
    /// Original parameter indices in the requested output order, grouped by load within each step.
    using LoadColumns = std::map<std::string, std::vector<int64_t>>;
    using JacobianColumns = std::map<std::string, LoadColumns>;

    /// One converged work condition exposed to the objective during differentiation.
    struct StaticSensitivityState
    {
        torch::Tensor m_gc;                              ///< Reduced equilibrium displacement on CPU.
        std::map<std::string, torch::Tensor> m_jacobian; ///< [GC, requested column] by load name.

        /// Borrows the analysis assembly and the solved step for the objective callback.
        /// @param[in,out] p_assembly One prepared CPU assembly for the entire analysis.
        /// @param[in] p_result Equilibrium supplying the displacement and target loads.
        StaticSensitivityState(Assembly &p_assembly, const StaticResult &p_result)
            : m_gc(p_result.m_gc.detach().clone()), m_assembly(p_assembly), m_work_condition(p_result.m_work_condition)
        {
        }

        /// Applies this state's loads to the shared assembly.
        /// @return Borrowed assembly whose active loads change when another state is selected.
        const Assembly &apply() const
        {
            this->m_assembly.apply(nullptr, this->m_work_condition, 1.);
            return this->m_assembly;
        }

    private:
        Assembly &m_assembly;                  ///< Assembly shared by all states in the callback.
        const WorkCondition &m_work_condition; ///< Solved loads borrowed from the analyzer.
    };

    /// Static load Jacobians and adjoint derivatives at selected converged work conditions.
    class StaticSensitivityAnalyzer final
    {
    public:
        /// Retains a definition tree and the equilibria to analyze, including results loaded from disk.
        /// @param[in] p_definition Model inputs at the solved design.
        /// @param[in] p_results Step snapshots, indexed by work-condition name.
        explicit StaticSensitivityAnalyzer(const AssemblyDefinition &p_definition,
                                           const std::vector<StaticResult> &p_results = {});

        /// Adds one result and verifies its model identity.
        /// @param[in] p_result Result of a distinct work condition on this model.
        void add_result(const StaticResult &p_result);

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
        /// @param[in] p_apply_design Binds the solved parameter values and design graph on a local definition.
        /// @param[in] p_objective Scalar objective depending on at least one selected displacement GC.
        /// @return Detached CPU derivative with the shape and dtype of p_design.
        torch::Tensor get_sensitivity(
            const std::vector<std::string> &p_steps, const torch::Tensor &p_design,
            const std::function<void(AssemblyDefinition &, const torch::Tensor &)> &p_apply_design,
            const std::function<torch::Tensor(const std::map<std::string, StaticSensitivityState> &)> &p_objective)
            const;

        /// Differentiates a scalar objective through both equilibrium and the requested load Jacobians.
        ///
        /// @param[in] p_steps Unique converged work-condition names.
        /// @param[in] p_loads Whole load blocks for all steps. Leave empty when requesting individual columns.
        /// @param[in] p_design Floating design tensor at the solved point.
        /// @param[in] p_apply_design Binds the solved parameter values and design graph on a local definition.
        /// @param[in] p_objective Scalar objective evaluated once over all selected states.
        /// @param[in] p_columns Optional step-to-load selections. Unlisted steps receive no Jacobians.
        /// @return Detached CPU derivative including direct, equilibrium and Jacobian contributions.
        torch::Tensor get_jacobian_sensitivity(
            const std::vector<std::string> &p_steps, const std::vector<std::string> &p_loads,
            const torch::Tensor &p_design,
            const std::function<void(AssemblyDefinition &, const torch::Tensor &)> &p_apply_design,
            const std::function<torch::Tensor(const std::map<std::string, StaticSensitivityState> &)> &p_objective,
            const JacobianColumns &p_columns = {}) const;

    private:
        std::shared_ptr<const AssemblyDefinition> m_definition; ///< Frozen definition of the solved design.
        std::string m_model_hash;                               ///< Model identity shared by all selected equilibria.
        std::map<std::string, StaticResult> m_results;          ///< Owned CPU results by work condition.

        /// Rebuilds a CPU model from the solved definition, optionally reconnecting the design graph.
        /// @param[in] p_design Differentiable design values for the selected equilibria.
        /// @param[in] p_apply_design Replaces definition inputs before constructing components.
        /// @return Numbered and prepared assembly ready for work-condition assignment.
        std::shared_ptr<Assembly> _build_assembly(
            const torch::Tensor &p_design = {},
            const std::function<void(AssemblyDefinition &, const torch::Tensor &)> &p_apply_design = {}) const;

        /// Checks that the selected results belong to this assembly, converged and contain the requested loads.
        ///
        /// @param[in] p_steps Requested work conditions.
        /// @param[in] p_loads Requested load names.
        /// @return Validated steps in request order, borrowed from this analyzer.
        std::vector<std::reference_wrapper<const StaticResult>> _get_results(
            const std::vector<std::string> &p_steps, const std::vector<std::string> &p_loads) const;
    };
} // namespace torchfea
