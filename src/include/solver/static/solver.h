#pragma once
#include "solver/basesolver.h"
#include <optional>
#include <functional>
#include "model/assembly.h"
#include "solver/static/result.h"
#include "solver/static/continuation.h"
#include "types/sparse.h"
#include "utils/tensor.h"
#include <iosfwd>
namespace torchfea
{
    /// Autograd inputs at one equilibrium of a load-Jacobian objective.
    struct JacobianSensitivityStep
    {
        Tensor m_gc;                   ///< Solved independent coordinates.
        std::vector<Tensor> m_columns; ///< Jacobian blocks in selected load order.
        Tensor m_loads;                ///< Independent parameters of the selected loads.
        Tensor m_equilibrium_residual; ///< Residual on the original design graph.
        Tensor m_residual;             ///< Residual rebuilt with independent loads.
    };

    class StaticImplicitSolver : public BaseSolver
    {
      public:
        double m_tolerance = 1e-5;
        bool m_strict_tolerance = false;
        int m_max_iterations = 10000;
        Continuation m_continuation;
        /// Computes the load columns of dGC/dp at equilibrium, in the caller's load order.
        ///
        /// @param[in] p_assembly Geometry, constraints and loads of the analysis.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_columns Column indices in the requested order.
        /// @param[in] p_solve Optional solve using the factorization retained by the result.
        /// @return Load columns of dGC/dp at equilibrium, in the caller's load order.
        Tensor get_jacobian(const Assembly &p_assembly, const Tensor &p_gc, at::IntArrayRef p_columns,
                            const std::function<Tensor(const Tensor &)> &p_solve = {}) const;
        /// Returns the reduced residual and the COO indices and values of its analytic tangent.
        ///
        /// @param[in] p_assembly Geometry, constraints and loads of the analysis.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @return Reduced residual and the COO indices and values of its analytic tangent.
        std::tuple<Tensor, Tensor, Tensor> get_stiffness_matrix(const Assembly &p_assembly,
                                                                const Tensor &p_gc) const;

        /// Differentiates a scalar objective of the equilibrium coordinates and load Jacobian.
        /// @param[in] p_objective Objective on the retained autograd graph.
        /// @param[in] p_design Independent tensor of design variables.
        /// @param[in] p_step Solved state and residual graphs.
        /// @param[in] p_solve Linear solve using the state's factorized stiffness.
        /// @return Total objective derivative in the shape of the design.
        Tensor get_jacobian_sensitivity(const Tensor &p_objective, const Tensor &p_design,
                                        const JacobianSensitivityStep &p_step,
                                        const std::function<Tensor(const Tensor &)> &p_solve) const;

        /// Accumulates equilibrium adjoints for a joint objective over multiple load steps.
        /// @param[in] p_objective Joint scalar objective at fixed coordinates and Jacobians.
        /// @param[in] p_design Independent design tensor used for all equilibria.
        /// @param[in] p_steps Number of solved load steps in objective order.
        /// @param[in] p_next Restores the next step's working conditions, residual graphs and factors.
        /// @param[in] p_solve Linear solve using the current step's factorized stiffness.
        /// @return Total objective derivative in the shape of the design.
        Tensor get_jacobian_sensitivity_multistep(const Tensor &p_objective, const Tensor &p_design,
                                                  int64_t p_steps,
                                                  const std::function<JacobianSensitivityStep()> &p_next,
                                                  const std::function<Tensor(const Tensor &)> &p_solve) const;

        /// Collects objective partials with respect to the equilibrium and the requested load columns.
        ///
        /// @param[in] p_objective Scalar objective on the retained autograd graph.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_jacobians Equilibrium Jacobian blocks in selected load order.
        /// @return Objective partials with respect to the equilibrium and the requested load columns.
        static std::tuple<Tensor, Tensor> objective_partials(const Tensor &p_objective, const Tensor &p_gc,
                                                             at::TensorList p_jacobians);

        /// Computes the load-direction residual work and the associated stiffness-derivative right-hand side.
        ///
        /// @param[in] p_residual Assembled residual in the current coordinate basis.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_loads Load parameters in native assembly order.
        /// @param[in] p_jacobian Derivative of the equilibrium coordinates with respect to the selected
        /// loads.
        /// @param[in] p_adjoint Solution of the transposed equilibrium system.
        /// @return Load-direction residual work and the associated stiffness-derivative right-hand side.
        static std::tuple<Tensor, Tensor> jacobian_work(const Tensor &p_residual, const Tensor &p_gc,
                                                        const Tensor &p_loads, const Tensor &p_jacobian,
                                                        const Tensor &p_adjoint);

        /// Differentiates the work contraction with respect to the design tensor.
        ///
        /// @param[in] p_work Scalar residual work on the design graph.
        /// @param[in] p_design Tensor of design variables to differentiate.
        /// @return Work contraction with respect to the design tensor.
        static Tensor design_derivative(const Tensor &p_work, const Tensor &p_design);

        /// Solves K W = -dJ/dGC using the analytic tangent at the converged state.
        /// @param[in] p_assembly Model at the solved work conditions.
        /// @param[in] p_gc Converged generalized coordinates.
        /// @param[in] p_objective_gc Objective gradient in reduced coordinates.
        /// @return Adjoint vector in the same coordinate order.
        at::Tensor solve_adjoint(const Assembly &p_assembly, const at::Tensor &p_gc,
                                 const at::Tensor &p_objective_gc) const;
        /// Combines the direct objective derivative with the equilibrium adjoint contribution.
        ///
        /// @param[in] p_assembly Assembly at the solved work conditions and design.
        /// @param[in] p_gc Converged independent coordinates.
        /// @param[in] p_objective_gc Partial derivative of the objective with respect to GC.
        /// @param[in] p_objective_design Direct design derivative at fixed GC, undefined if absent.
        /// @param[in] p_work_derivative Computes the design derivative of W.T R at fixed GC and W.
        /// @return Total derivative in the shape and dtype of the design gradient.
        at::Tensor get_sensitivity(const Assembly &p_assembly, const at::Tensor &p_gc,
                                   const at::Tensor &p_objective_gc, const at::Tensor &p_objective_design,
                                   const std::function<at::Tensor(const at::Tensor &)> &p_work_derivative) const;
        /// Solves reduced equilibrium by Newton iteration with an energy line search.
        ///
        /// @param[in] p_assembly Assembly containing the mesh and configured analysis objects.
        /// @param[in] p_log Optional stream borrowed for the duration of the solve.
        /// @param[in] p_initial Starting coordinates in reduced degree-of-freedom order.
        /// @return Nodal displacement, reduced coordinates and convergence statistics.
        /// @throws std::runtime_error If equilibrium or factorization fails.
        StaticResult solve(const Assembly &p_assembly,
                           std::optional<std::reference_wrapper<std::ostream>> p_log = std::nullopt,
                           const Vector &p_initial = Vector{}) const;
    };
} // namespace torchfea
