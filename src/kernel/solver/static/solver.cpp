#include "solver/static/solver.h"

#include "model/assembly/potential.h"
#include "solver/sparse_solver.h"
#include "solver/iteration_output.h"
#include "utils/logger.h"
#include <torch/csrc/autograd/autograd.h>
#include "model/assembly/reduced_coordinates.h"
#include <cmath>
#include <cstring>
#include <chrono>
#include <iomanip>

namespace torchfea
{
    namespace
    {
        constexpr auto log_name = "torchfea.solver.static.solver";

        /// Evaluates the potential and its requested derivatives.
        ///
        /// @param[in] p_assembly Geometry, constraints and loads of the analysis.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @return Potential energy and the requested derivative fields.
        Evaluation evaluate_tangent(const Assembly &p_assembly, const Tensor &p_gc)
        {
            auto potential = p_assembly.prepare_potential();
            TORCH_CHECK_VALUE(p_gc.device().is_cpu() && p_gc.scalar_type() == at::kDouble &&
                                  p_gc.dim() == 1 && p_gc.numel() == potential.size(),
                              "Invalid equilibrium coordinates");
            const auto gc = p_gc.contiguous();
            return potential.evaluate(Eigen::Map<const Vector>(gc.const_data_ptr<double>(), gc.numel()),
                                      true);
        }

        using Tensors = torch::autograd::variable_list;

        /// Computes a Jacobian-vector product without materializing the Jacobian.
        ///
        /// @param[in] p_output Residual field to differentiate.
        /// @param[in] p_inputs Tensors retained for differentiation.
        /// @param[in] p_directions Directions.
        /// @return Jacobian-vector product without materializing the Jacobian.
        Tensor directional_derivative(const Tensor &p_output, const Tensors &p_inputs,
                                      const Tensors &p_directions)
        {
            if (!p_output.requires_grad())
                return at::zeros_like(p_output);
            const auto seed = at::zeros_like(p_output).requires_grad_(true);
            const auto partials = torch::autograd::grad({p_output}, p_inputs, {seed}, true, true, true);
            auto product = seed.sum() * 0;
            for (size_t i = 0; i < partials.size(); ++i)
                if (partials[i].defined())
                    product = product + (partials[i] * p_directions[i]).sum();
            return torch::autograd::grad({product}, {seed}, {}, true, true).front();
        }
    } // namespace

    std::tuple<Tensor, Tensor, Tensor> StaticImplicitSolver::get_stiffness_matrix(const Assembly &p_assembly,
                                                                                  const Tensor &p_gc) const
    {
        const auto state = evaluate_tangent(p_assembly, p_gc);
        const auto &matrix = state.m_tangent;
        auto indices = at::empty({2, matrix.nonZeros()}, at::kLong);
        auto rows = indices.accessor<int64_t, 2>();
        int64_t entry = 0;
        for (int col = 0; col < matrix.outerSize(); ++col)
            for (Sparse::InnerIterator value(matrix, col); value; ++value, ++entry)
            {
                rows[0][entry] = value.row();
                rows[1][entry] = value.col();
            }
        return {
            at::tensor(at::ArrayRef<double>(state.m_residual.data(), state.m_residual.size()), at::kDouble),
            indices, at::tensor(at::ArrayRef<double>(matrix.valuePtr(), matrix.nonZeros()), at::kDouble)};
    }

    Tensor StaticImplicitSolver::get_jacobian(const Assembly &p_assembly, const Tensor &p_gc,
                                              at::IntArrayRef p_columns,
                                              const std::function<Tensor(const Tensor &)> &p_solve) const
    {
        TORCH_CHECK_VALUE(p_gc.device().is_cpu() && p_gc.scalar_type() == at::kDouble && p_gc.dim() == 1 &&
                              p_gc.numel() == ReducedCoordinates(p_assembly).size(),
                          "Invalid equilibrium coordinates");
        at::AutoGradMode grad(true);
        auto result = at::empty({p_gc.numel(), static_cast<int64_t>(p_columns.size())}, p_gc.options());
        if (p_columns.empty())
            return result;

        const auto values = p_assembly.load_parameters();
        const auto loads = at::tensor(values, at::kDouble).set_requires_grad(true);
        const auto gc = p_gc.detach().set_requires_grad(true);
        // BodyForce integrates its nodal values during initialize(). The reference JVP
        // replaces the live load parameters after initialization, leaving that integral fixed.
        std::vector<uint8_t> cached;
        for (const auto &load : p_assembly.m_loads)
            cached.insert(cached.end(), load.values().size(), load.m_kind == LoadKind::body_force);
        const auto effective = at::where(at::tensor(cached, at::kByte).to(at::kBool), loads.detach(), loads);
        const auto residual =
            p_assembly.assemble_force(gc, points(p_assembly.m_instance.m_part->m_nodes), effective);
        const auto seed = at::zeros_like(gc).set_requires_grad(true);
        // Reverse-over-reverse JVP, as in torch.autograd.functional.jvp in the reference solver.
        const auto weighted = torch::autograd::grad({residual}, {loads}, {seed}, true, true).front();
        for (size_t col = 0; col < p_columns.size(); ++col)
        {
            const auto index = p_columns[col];
            TORCH_CHECK_INDEX(index >= 0 && index < loads.numel(), "Invalid load column");
            const auto rhs = torch::autograd::grad({weighted[index]}, {seed}, {}, true).front().contiguous();
            result.select(1, col).copy_(rhs);
        }
        if (p_solve)
            return -p_solve(result);

        SparseSolver solver;
        solver.factorize(evaluate_tangent(p_assembly, p_gc).m_tangent);
        for (int64_t col = 0; col < result.size(1); ++col)
        {
            auto rhs = result.select(1, col).contiguous();
            const Vector solution =
                solver.solve(-Eigen::Map<const Vector>(rhs.const_data_ptr<double>(), gc.numel()));
            result.select(1, col).copy_(
                at::tensor(at::ArrayRef<double>(solution.data(), solution.size()), at::kDouble));
        }
        return result;
    }

    std::tuple<Tensor, Tensor> StaticImplicitSolver::objective_partials(const Tensor &p_objective,
                                                                        const Tensor &p_gc,
                                                                        at::TensorList p_jacobians)
    {
        Tensors inputs{p_gc};
        inputs.insert(inputs.end(), p_jacobians.begin(), p_jacobians.end());
        const auto gradients = torch::autograd::grad({p_objective}, inputs, {}, true, false, true);
        Tensors columns;
        for (size_t i = 1; i < inputs.size(); ++i)
            columns.push_back(gradients[i].defined() ? gradients[i] : at::zeros_like(inputs[i]));
        return {gradients[0].defined() ? gradients[0] : at::zeros_like(p_gc),
                columns.empty() ? p_gc.new_empty({p_gc.numel(), 0}) : at::cat(columns, 1)};
    }

    std::tuple<Tensor, Tensor> StaticImplicitSolver::jacobian_work(const Tensor &p_residual,
                                                                   const Tensor &p_gc, const Tensor &p_loads,
                                                                   const Tensor &p_jacobian,
                                                                   const Tensor &p_adjoint)
    {
        auto work = p_gc.new_zeros({});
        auto rhs = at::zeros_like(p_gc);
        for (int64_t i = 0; i < p_loads.numel(); ++i)
        {
            const auto adjoint = p_adjoint.select(1, i);
            if (!adjoint.any().item<bool>())
                continue;
            auto unit = at::zeros_like(p_loads);
            unit[i].fill_(1);
            // D_p R includes both the direct load derivative and K times the equilibrium Jacobian.
            const auto total =
                directional_derivative(p_residual, {p_gc, p_loads}, {p_jacobian.select(1, i), unit});
            work = work - (adjoint * total).sum();
            // For fixed J_i and W_i, D_u(D_p R) W_i equals (D_p K) W_i.
            rhs = rhs + directional_derivative(total, {p_gc}, {adjoint}).detach();
        }
        return {work, rhs};
    }

    Tensor StaticImplicitSolver::design_derivative(const Tensor &p_work, const Tensor &p_design)
    {
        if (!p_work.requires_grad())
            return at::zeros_like(p_design);
        const auto gradient = torch::autograd::grad({p_work}, {p_design}, {}, false, false, true).front();
        return gradient.defined() ? gradient : at::zeros_like(p_design);
    }

    Tensor StaticImplicitSolver::get_jacobian_sensitivity(
        const Tensor &p_objective, const Tensor &p_design, const JacobianSensitivityStep &p_step,
        const std::function<Tensor(const Tensor &)> &p_solve) const
    {
        return get_jacobian_sensitivity_multistep(
            p_objective, p_design, 1, [&p_step] { return p_step; }, p_solve);
    }

    Tensor StaticImplicitSolver::get_jacobian_sensitivity_multistep(
        const Tensor &p_objective, const Tensor &p_design, int64_t p_steps,
        const std::function<JacobianSensitivityStep()> &p_next,
        const std::function<Tensor(const Tensor &)> &p_solve) const
    {
        at::AutoGradMode grad(true);
        auto work = p_objective;
        for (int64_t index = 0; index < p_steps; ++index)
        {
            const auto step = p_next();
            const auto [dx, dy] = objective_partials(p_objective, step.m_gc, step.m_columns);
            const auto w0 = -p_solve(dx);
            const auto jacobian = step.m_columns.empty() ? dy : at::cat(step.m_columns, 1).detach();
            const auto w1 = p_solve(dy);
            const auto [load_work, rhs] =
                jacobian_work(step.m_residual, step.m_gc, step.m_loads, jacobian, w1);
            const auto correction = rhs.any().item<bool>() ? p_solve(rhs) : rhs;
            work = work + load_work + at::dot(w0 + correction, step.m_equilibrium_residual);
        }
        return design_derivative(work, p_design);
    }

    Tensor StaticImplicitSolver::solve_adjoint(const Assembly &p_assembly, const Tensor &p_gc,
                                               const Tensor &p_objective_gc) const
    {
        if (p_objective_gc.numel() != p_gc.numel())
            throw std::invalid_argument("Invalid objective coordinate gradient");
        const auto seed = p_objective_gc.contiguous();
        SparseSolver factor;
        factor.factorize(evaluate_tangent(p_assembly, p_gc).m_tangent);
        const Eigen::Map<const Vector> objective_gc(seed.const_data_ptr<double>(), seed.numel());
        const Vector adjoint = factor.solve(-objective_gc);
        return at::tensor(at::ArrayRef<double>(adjoint.data(), adjoint.size()), at::kDouble);
    }

    Tensor StaticImplicitSolver::get_sensitivity(
        const Assembly &p_assembly, const Tensor &p_gc, const Tensor &p_objective_gc,
        const Tensor &p_objective_design,
        const std::function<Tensor(const Tensor &)> &p_work_derivative) const
    {
        const auto adjoint = solve_adjoint(p_assembly, p_gc, p_objective_gc);
        const auto work_design = p_work_derivative(adjoint);
        if (!p_objective_design.defined())
            return work_design;
        if (work_design.sizes() != p_objective_design.sizes())
            throw std::invalid_argument("Inconsistent design gradient dimensions");
        return work_design + p_objective_design;
    }

    namespace
    {
        /// Attempts a Newton solve at the current load factor.
        ///
        /// @param[in,out] p_potential Assembly potential supplying energy, residual and tangent.
        /// @param[in] p_options Solver or continuation settings.
        /// @param[in,out] p_gc Independent generalized coordinates.
        /// @param[in,out] p_trial State and diagnostics for this trial increment.
        /// @param[in] p_log Optional stream for iteration diagnostics.
        /// @return True when the increment converged.
        bool solve_increment(Potential &p_potential, const StaticImplicitSolver &p_options, Vector &p_gc,
                             StaticResult &p_trial, std::optional<std::reference_wrapper<std::ostream>> p_log)
        {
            auto &logger = Logger::instance();
            SparseSolver linear_solver;
            int small_steps = 0;
            double previous_alpha = 0;
            const auto started = SolverClock::now();
            for (int iteration = 0; iteration <= p_options.m_max_iterations; ++iteration)
            {
                const auto step_start = SolverClock::now();
                auto state = p_potential.evaluate(p_gc, true);
                const auto assembled = SolverClock::now();
                const double error = state.m_residual.lpNorm<Eigen::Infinity>();
                p_trial.m_iterations = iteration + 1;
                if (p_log)
                    p_log->get() << std::setprecision(12) << "iteration " << iteration << "  energy "
                                 << state.m_energy << "  max|R| " << error << std::endl;
                if (!state.m_residual.allFinite() || !std::isfinite(state.m_energy))
                    throw std::runtime_error("Nonfinite equilibrium state");

                if (p_options.m_strict_tolerance && error <= p_options.m_tolerance)
                    return true;

                Vector direction = linear_solver.newton_step(state.m_tangent, state.m_residual,
                                                              p_potential.device(), previous_alpha);
                const auto solved = SolverClock::now();
                const double step_length = direction.lpNorm<Eigen::Infinity>();
                double slope = direction.dot(state.m_residual);
                if (slope > 0)
                {
                    logger.write(TORCHFEA_LOG_WARNING, log_name,
                                 "the newton dirction is not the decrease direction");
                    direction = -direction;
                    slope = -slope;
                }
                double alpha = 1, energy = state.m_energy;
                Vector trial;
                const double roundoff =
                    p_options.m_strict_tolerance
                        ? 32 * std::numeric_limits<double>::epsilon() * (1 + std::abs(state.m_energy))
                        : 0.;
                for (; alpha >= 1e-12; alpha *= 0.5)
                {
                    trial = p_gc + alpha * direction;
                    energy = p_potential.evaluate(trial, false).m_energy;
                    if (std::isfinite(energy) && energy <= state.m_energy + 0.3 * slope * alpha + roundoff &&
                        alpha * step_length <= 1e10)
                        break;
                }
                if (alpha < 1e-12)
                    return error <= p_options.m_tolerance;
                previous_alpha = alpha;
                small_steps = alpha < 0.1 ? small_steps + 1 : std::max(0, small_steps - 5);
                if (small_steps > 10)
                    return false;
                p_gc = std::move(trial);
                const auto finished = SolverClock::now();
                const std::array times{elapsed(step_start, assembled), elapsed(assembled, solved),
                                       elapsed(solved, finished), elapsed(step_start, finished)};
                for (size_t i = 0; i < times.size(); ++i)
                    p_trial.m_time_items[i].push_back(times[i]);
                print_iteration(iteration + 1, alpha, elapsed(started, finished), energy,
                                energy - state.m_energy, error, times);
                if (!p_options.m_strict_tolerance &&
                    ((step_length < p_options.m_tolerance && error < p_options.m_tolerance) || error < 1e-6))
                    return true;
            }
            logger.write(TORCHFEA_LOG_WARNING, log_name, "maximum iteration reached");
            return false;
        }
    } // namespace

    StaticResult StaticImplicitSolver::solve(const Assembly &p_assembly,
                                             std::optional<std::reference_wrapper<std::ostream>> p_log,
                                             const Vector &p_initial) const
    {
        auto &logger = Logger::instance();
        logger.write(TORCHFEA_LOG_INFO, log_name, "------------------------ FEA Start ------------------------");
        m_continuation.validate();
        if (!p_assembly.m_instance.m_part || !std::isfinite(m_tolerance) || m_tolerance <= 0 ||
            m_max_iterations < 1)
            throw std::invalid_argument("Invalid static solve configuration");
        const auto started = SolverClock::now();
        const int count = reduced_size(p_assembly);
        if (count == 0 || (p_initial.size() && p_initial.size() != count))
            throw std::invalid_argument("Invalid initial equilibrium coordinate count");
        Vector accepted = p_initial.size() ? p_initial : Vector::Zero(count);
        const Assembly &assembly = p_assembly;
        auto potential = assembly.prepare_potential();
        StaticResult result{};
        double factor = 0, increment = std::min(m_continuation.m_initial, m_continuation.m_maximum);
        int cutbacks = 0;
        // Scale continuous loads on each attempt; keep the last accepted coordinates and timings.
        while (factor < 1 - 1e-14)
        {
            const double trial_increment = std::min(increment, 1 - factor);
            const double target = factor + trial_increment;
            potential.set_load_factor(target);
            Vector trial = accepted;
            StaticResult step{};
            bool success = false;
            try
            {
                success = solve_increment(potential, *this, trial, step, p_log);
            }
            catch (const std::runtime_error &error)
            {
                logger.write(TORCHFEA_LOG_WARNING, log_name, "load increment ", std::setprecision(6), target,
                             " failed with RuntimeError: ", error.what());
            }
            result.m_iterations = step.m_iterations;
            if (success)
            {
                accepted = std::move(trial);
                factor = target;
                result.m_time_items = std::move(step.m_time_items);
                increment = std::min(m_continuation.m_maximum, trial_increment * m_continuation.m_growth);
                continue;
            }
            if (++cutbacks >= m_continuation.m_max_cutbacks ||
                trial_increment <= m_continuation.m_minimum * (1 + 1e-12))
            {
                logger.write(TORCHFEA_LOG_WARNING, log_name, "static solve stopped at load factor ",
                             std::setprecision(6), factor, " after ", cutbacks, " cutbacks");
                break;
            }
            increment = std::max(m_continuation.m_minimum, trial_increment * m_continuation.m_cutback);
        }
        potential.set_load_factor(factor);
        logger.write(TORCHFEA_LOG_INFO, log_name, "total_iter:", result.m_iterations,
                     ", total_time:", fixed_decimal(elapsed(started, SolverClock::now())));
        auto state = potential.evaluate(accepted, true);
        result.m_energy = state.m_energy;
        result.m_residual = state.m_residual.lpNorm<Eigen::Infinity>();
        result.m_generalized_coordinates.assign(accepted.begin(), accepted.end());
        const auto displacement =
            (potential.positions(accepted) - points(assembly.m_instance.m_part->m_nodes)).contiguous();
        result.m_displacement.resize(displacement.size(0));
        std::memcpy(result.m_displacement.data(), displacement.const_data_ptr<double>(),
                    displacement.nbytes());
        for (const auto &load : assembly.m_loads)
        {
            for (double value : load.values())
            {
                result.m_work_conditions.m_load_names.push_back(load.m_name);
                result.m_work_conditions.m_load_values.push_back(value);
            }
        }
        result.m_total_time = elapsed(started, SolverClock::now());
        result.m_converged = factor >= 1 - 1e-14;
        result.m_load_factor = factor;
        logger.write(TORCHFEA_LOG_INFO, log_name, "max_error:", scientific_decimal(result.m_residual));
        logger.write(TORCHFEA_LOG_INFO, log_name, "------------------------ FEA Finished ------------------------");
        return result;
    }
} // namespace torchfea
