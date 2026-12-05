#pragma once
#include <optional>
#include <functional>
#include "model/assembly.h"
#include "solver/static/result.h"
#include "solver/static/continuation.h"
#include "types/sparse.h"
#include <iosfwd>
namespace torchfea
{
    class StaticImplicitSolver
    {
      public:
        double m_tolerance = 1e-5;
        bool m_strict_tolerance = false;
        int m_max_iterations = 10000;
        Continuation m_continuation;
        /// Solves K W = -dJ/dGC using the analytic tangent at the converged state.
        /// @param[in] p_assembly Model at the solved work conditions.
        /// @param[in] p_gc Converged generalized coordinates.
        /// @param[in] p_objective_gc Objective gradient in reduced coordinates.
        /// @return Adjoint vector in the same coordinate order.
        Vector solve_adjoint(const Assembly &p_assembly, const Vector &p_gc,
                             const Vector &p_objective_gc) const;
        /// Differentiates a scalar objective at equilibrium using the discrete adjoint method.
        /// @param[in] p_assembly Assembly at the solved work conditions and design.
        /// @param[in] p_gc Converged independent coordinates.
        /// @param[in] p_objective_derivatives Computes partial derivatives of J w.r.t. GC and design.
        /// @param[in] p_work_derivative Differentiates W.T R w.r.t. design at fixed GC and W.
        /// @return Total design gradient in the caller's variable order.
        Vector get_sensitivity(const Assembly &p_assembly, const Vector &p_gc,
                               const std::function<std::pair<Vector, Vector>()> &p_objective_derivatives,
                               const std::function<Vector(const Vector &)> &p_work_derivative) const;
        /// Solves reduced equilibrium by Newton iteration with an energy line search.
        /// @param[in] p_assembly Assembly containing the mesh and configured analysis objects.
        /// @param[in] p_log Optional stream borrowed for the duration of the solve.
        /// @return Nodal displacement, reduced coordinates and convergence statistics.
        /// @throws std::runtime_error If equilibrium or factorization fails.
        StaticResult solve(const Assembly &p_assembly,
                           std::optional<std::reference_wrapper<std::ostream>> p_log = std::nullopt,
                           const Vector &p_initial = Vector{}) const;
    };
} // namespace torchfea
