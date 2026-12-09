#pragma once

#include "model/assembly.h"
#include "solver/base_result.h"
#include "solver/sparse_solver.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace torchfea
{
    /// Stores a detached equilibrium state, work conditions and optional load derivatives.
    class StaticResult : public BaseResult
    {
      public:
        /// Constructs the StaticResult from the supplied model data.
        ///
        /// @param[in] p_GC Reduced coordinate vector [n_free] in the order of the active masks.
        /// @param[in] p_work_conditions Load parameters and enabled flags for the computation.
        /// @param[in] p_jacobian Load name to detached displacement Jacobian [n_free, n_parameters].
        /// @param[in] p_total_time Elapsed solver time in seconds.
        /// @param[in] p_time_items Per-iteration times in seconds for assembly, linear solve, line
        ///     search and full step.
        /// @param[in] p_converged Whether the requested final load factor was reached.
        /// @param[in] p_model_hash Optional model identity associated with the result.
        /// @param[in] p_compatibility_hash Optional identity for checking result compatibility.
        StaticResult(
            const torch::Tensor &p_GC, std::optional<WorkCondition> p_work_conditions,
            const std::map<std::string, torch::Tensor> &p_jacobian = {},
            double p_total_time = 0., std::map<std::string, std::vector<double>> p_time_items = {},
            bool p_converged = true, std::optional<std::string> p_model_hash = {},
            std::optional<std::string> p_compatibility_hash = {});
        /// Writes the converged state, work condition, timings and identity as a compressed NPZ.
        ///
        /// @param[in] p_path Destination path. A model hash must be present.
        void save(const std::filesystem::path &p_path) const override;
        /// Restores an archived equilibrium and clears transient factorization data.
        ///
        /// @param[in] p_path Source NPZ file.
        /// @return Restored static result.
        static std::shared_ptr<StaticResult> load(const std::filesystem::path &p_path);
        /// Takes a shallow copy of the persistent Python result state.
        /// @return Result state with tensor handles shared and sparse factor handles cleared.
        StaticResult getstate() const;
        /// Applies a saved result state and invalidates the sparse factorization.
        /// @param[in] p_state Snapshot produced by getstate().
        void setstate(const StaticResult &p_state);
        /// Restores the result work condition and factorizes its reduced tangent.
        ///
        /// @param[in,out] p_assembly Assembly that owns the model registries and coordinate layout.
        void factorize_stiffness_matrix(Assembly &p_assembly);
        /// Releases the cached solver and sparse stiffness tensor.
        void remove_stored_factorization();
        /// Detaches this object's tensor attributes for the solver cleanup traversal.
        ///
        /// @param[in,out] p_graph Traversal retaining object identities and shared storage.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

        /// Load name to detached displacement Jacobian [n_free, n_parameters].
        std::map<std::string, torch::Tensor> m_jacobian;
        /// Load parameters and enabled flags, empty for archives storing a Python None.
        std::optional<WorkCondition> m_work_conditions;
        /// Sparse solver holding the cached factors at the result coordinates.
        std::shared_ptr<SparseSolver> m_K_solver;
        /// Sparse stiffness matrix of the cached solver.
        torch::Tensor m_K_sp;
        /// Whether reusable stiffness factors are available.
        bool m_if_factorized = false;
        /// Elapsed solver time in seconds.
        double m_total_time;
        /// Per-iteration times in seconds for assembly, linear solve, line search and full step.
        std::map<std::string, std::vector<double>> m_time_items;
    };
} // namespace torchfea
