#pragma once
#include <optional>
#include <functional>
#include "fea_inp.h"
#include "solver/static/solver.h"
namespace torchfea
{
    class FEAController
    {
      public:
        FeaInp m_input;
        Assembly m_assembly;
        StaticImplicitSolver m_solver;
        /// Creates a controller with one instance of the imported part.
        /// @param[in] p_input Owned INP definition moved into the controller.
        /// @return Controller owning the model definition.
        static FEAController from_inp(FeaInp p_input);
        /// Solves static equilibrium using the configured assembly and solver.
        /// @param[in] p_log Optional stream borrowed for the duration of the solve.
        /// @param[in] p_keep_adjoint Retains the converged factorization for pressure sensitivities.
        /// @return Converged result.
        /// @throws std::runtime_error If equilibrium or factorization fails.
        StaticResult solve(std::optional<std::reference_wrapper<std::ostream>> p_log = std::nullopt,
                           bool p_keep_adjoint = false) const;
        /// Saves the reproducible model definition.
        /// @param[in] p_path Filesystem path to the native input or archive.
        /// @param[in] p_include_source Includes the source snapshot used to build the library.
        void save_model(const std::filesystem::path &p_path, bool p_include_source = true) const;
        /// Restores an archived model.
        /// @param[in] p_path Filesystem path to the native input or archive.
        /// @return Controller with the archived analysis configuration.
        static FEAController load_model(const std::filesystem::path &p_path);
    };

} // namespace torchfea
