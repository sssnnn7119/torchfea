#pragma once
#include <optional>
#include <functional>
#include "model/assembly.h"
#include "solver/static/result.h"
#include <iosfwd>
namespace torchfea
{
    class StaticImplicitSolver
    {
      public:
        double m_tolerance = 1e-8;
        int m_max_iterations = 100;
        /// Solves reduced equilibrium by Newton iteration with an energy line search.
        /// @param[in] p_assembly Assembly containing the mesh and configured analysis objects.
        /// @param[in] p_log Optional stream borrowed for the duration of the solve.
        /// @param[in] p_keep_adjoint Retains the converged factorization for pressure sensitivities.
        /// @return Nodal displacement, reduced coordinates and convergence statistics.
        /// @throws std::runtime_error If equilibrium or factorization fails.
        StaticResult solve(const Assembly &p_assembly,
                           std::optional<std::reference_wrapper<std::ostream>> p_log = std::nullopt,
                           bool p_keep_adjoint = false) const;
    };
} // namespace torchfea
