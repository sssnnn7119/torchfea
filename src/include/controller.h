#pragma once

#include "assembly/assembly.h"
#include "solver/static/solver.h"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace torchfea
{
    /// Retains named source parts and owns one assembly with its runtime and one static solver.
    class FEAController final
    {
    public:
        /// Takes ownership of model inputs and initializes the single calculation runtime.
        ///
        /// @param[in] p_definition Move-only assembly configuration transferred with std::move.
        /// @param[in] p_parts Optional named meshes retained in addition to the parts referenced by
        /// instances; each registered pointer must be valid.
        /// @param[in] p_options Newton and continuation controls for the owned static solver.
        /// @param[in] p_device Device for the model's reference geometry and assembled coordinates.
        FEAController(AssemblyDefinition p_definition,
                      std::map<std::string, std::shared_ptr<Part>> p_parts = {}, StaticOptions p_options = {},
                      torch::Device p_device = torch::kCPU);

        /// Destroys the solver, then the assembly with its runtime, then the named source parts.
        ~FEAController();

        /// Borrows the named part registry for model inspection and conversion.
        ///
        /// @return Registry borrowed for this controller's lifetime.
        const std::map<std::string, std::shared_ptr<Part>> &get_parts() const;

        /// Looks up a registered source part for model edits.
        ///
        /// @param[in] p_name Registered part name; unknown names raise std::out_of_range.
        /// @return Source part borrowed for this controller's lifetime; refresh the assembly after edits.
        Part &get_part(const std::string &p_name);

        /// Provides read-only access to a registered source part.
        ///
        /// @param[in] p_name Registered part name; unknown names raise std::out_of_range.
        /// @return Source part borrowed for this controller's lifetime.
        const Part &get_part(const std::string &p_name) const;

        /// Provides access to the controller-owned source assembly for model edits.
        ///
        /// @return Assembly borrowed for this controller's lifetime; refresh runtimes after edits.
        Assembly &get_assembly();

        /// Provides read-only access to the controller-owned source assembly.
        ///
        /// @return Assembly borrowed for this controller's lifetime.
        const Assembly &get_assembly() const;

        /// Provides access to the owned solver for named work-condition configuration.
        ///
        /// @return Solver borrowed until replacement or controller destruction.
        StaticImplicitSolver &get_solver();

        /// Provides read-only access to the owned solver and its latest work-condition states.
        ///
        /// @return Solver borrowed until replacement or controller destruction.
        const StaticImplicitSolver &get_solver() const;

        /// Replaces the owned static solver by transferring exclusive ownership.
        ///
        /// @param[in] p_solver Required solver whose ownership is transferred with std::move.
        void set_solver(std::unique_ptr<StaticImplicitSolver> p_solver);

        /// Solves the owned solver's work-condition tree on its configured worker devices.
        ///
        /// @param[in] p_gc0 Optional root initial displacement vector, float64 on the runtime device.
        /// @return Accepted static states in registered step order, as supplied by the solver.
        std::vector<StaticResult> solve(const torch::Tensor &p_gc0 = {});

        /// Evaluates a scalar objective's total design gradient through the owned static solver.
        ///
        /// @param[in] p_name Converged work-condition name from the latest solve.
        /// @param[in] p_design Design values at the solved equilibrium.
        /// @param[in] p_apply_design Assigns supplied design values to model parameters.
        /// @param[in] p_objective Scalar objective of the runtime and independent displacements.
        /// @return Total design gradient with the same shape as p_design.
        torch::Tensor get_sensitivity(
            const std::string &p_name, const torch::Tensor &p_design,
            const std::function<void(const torch::Tensor &)> &p_apply_design,
            const std::function<torch::Tensor(const AssemblyRuntime &, const torch::Tensor &)> &p_objective);

    private:
        std::map<std::string, std::shared_ptr<Part>> m_parts; ///< Registered source meshes retained here.
        std::unique_ptr<Assembly> m_assembly;                 ///< Owned model including its inputs and calculation runtime.
        std::unique_ptr<StaticImplicitSolver>
            m_solver; ///< Owned solver destroyed before its borrowed runtime.
    };
} // namespace torchfea
