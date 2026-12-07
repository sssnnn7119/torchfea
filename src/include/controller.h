#pragma once
#include <optional>
#include <functional>
#include "io/archive.h"
#include "io/inp.h"
#include "solver/static/solver.h"
namespace torchfea
{
    class FEAController
    {
      public:
        FeaInp m_input;
        AssemblySnapshot m_assembly;
        StaticImplicitSolver m_solver;
        /// Creates a controller from the solid parts in an input deck.
        /// @param[in] p_input Owned INP definition moved into the controller.
        /// @return Controller owning the model definition.
        static FEAController from_inp(FeaInp p_input);
        /// Initializes the assembly's numerical objects and independent coordinate layout.
        /// @return Prepared assembly for the solver.
        AssemblyAnalysis initialize() const;
        /// Solves static equilibrium using the configured assembly and solver.
        /// @param[in] p_log Optional stream borrowed for the duration of the solve.
        /// @param[in] p_initial Starting coordinates in reduced degree-of-freedom order.
        /// @return Converged result.
        /// @throws std::runtime_error If equilibrium or factorization fails.
        StaticResult solve(std::optional<std::reference_wrapper<std::ostream>> p_log = std::nullopt,
                           const Vector &p_initial = Vector{}) const;
        /// Saves the reproducible model definition.
        /// @param[in] p_path Filesystem path to the native input or archive.
        /// @param[in] p_include_source Includes the source snapshot used to build the library.
        /// @param[in] p_record Optional editable definition to commit with the model.
        void save_model(const std::filesystem::path &p_path, bool p_include_source = true,
                        const std::optional<ArchiveRecordInput> &p_record = std::nullopt) const;
        /// Restores an archived model.
        /// @param[in] p_path Filesystem path to the native input or archive.
        /// @return Controller with the archived analysis configuration.
        static FEAController load_model(const std::filesystem::path &p_path);
    };

} // namespace torchfea
