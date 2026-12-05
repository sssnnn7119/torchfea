#include "solver/static/solver.h"

#include "model/assembly/potential.h"
#include "solver/sparse_solver.h"
#include "solver/iteration_output.h"
#include "utils/logger.h"
#include <cmath>
#include <cstring>
#include <chrono>
#include <iomanip>

namespace torchfea
{
    namespace
    {
        constexpr auto log_name = "torchfea.solver.static.solver";
    } // namespace

    Vector StaticImplicitSolver::solve_adjoint(const Assembly &p_assembly, const Vector &p_gc,
                                               const Vector &p_objective_gc) const
    {
        if (p_objective_gc.size() != p_gc.size())
            throw std::invalid_argument("Invalid objective coordinate gradient");
        SparseSolver factor;
        {
            Potential potential(p_assembly);
            if (p_gc.size() != potential.size())
                throw std::invalid_argument("Equilibrium coordinate count does not match the model");
            factor.factorize(potential.evaluate(p_gc, true).m_tangent);
        }
        return factor.solve(-p_objective_gc);
    }

    Vector StaticImplicitSolver::get_sensitivity(
        const Assembly &p_assembly, const Vector &p_gc,
        const std::function<std::pair<Vector, Vector>()> &p_objective_derivatives,
        const std::function<Vector(const Vector &)> &p_work_derivative) const
    {
        const auto [objective_gc, objective_design] = p_objective_derivatives();
        const Vector adjoint = solve_adjoint(p_assembly, p_gc, objective_gc);
        const Vector work_design = p_work_derivative(adjoint);
        if (work_design.size() != objective_design.size())
            throw std::invalid_argument("Inconsistent design gradient dimensions");
        return objective_design + work_design;
    }

    namespace
    {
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
        const int count = ReducedCoordinates(p_assembly).size();
        if (count == 0 || (p_initial.size() && p_initial.size() != count))
            throw std::invalid_argument("Invalid initial equilibrium coordinate count");
        Vector accepted = p_initial.size() ? p_initial : Vector::Zero(count);
        const Assembly &assembly = p_assembly;
        Potential potential(assembly);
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
            for (double value : load.m_parameters)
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
