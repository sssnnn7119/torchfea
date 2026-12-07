#include "solver/static/solver.h"

#include "model/assembly/analysis.h"
#include "solver/sparse_solver.h"
#include "utils/logger.h"
#include <torch/csrc/autograd/autograd.h>
#include "model/assembly/reduced_coordinates.h"
#include <cmath>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace torchfea
{
    void Continuation::validate() const
    {
        if (!(m_initial > 0 && m_initial <= 1 && m_minimum > 0 && m_minimum <= m_maximum && m_maximum <= 1 &&
              m_cutback > 0 && m_cutback < 1 && m_growth >= 1 && m_max_cutbacks >= 0))
            throw std::invalid_argument("Invalid load continuation options");
    }

    namespace
    {
        constexpr auto log_name = "torchfea.solver.static.solver";

        /// Evaluates the potential and its requested derivatives.
        ///
        /// @param[in] p_assembly Geometry, constraints and loads of the analysis.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @return AssemblyAnalysis energy and the requested derivative fields.
        Evaluation evaluate_tangent(const AssemblySnapshot &p_assembly, const Tensor &p_gc)
        {
            auto potential = p_assembly.initialize();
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

    std::tuple<Tensor, Tensor, Tensor> StaticImplicitSolver::get_stiffness_matrix(const AssemblySnapshot &p_assembly,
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

    Tensor StaticImplicitSolver::get_jacobian(const AssemblySnapshot &p_assembly, const Tensor &p_gc,
                                              at::IntArrayRef p_columns,
                                              const std::function<Tensor(const Tensor &)> &p_solve) const
    {
        TORCH_CHECK_VALUE(p_gc.device().is_cpu() && p_gc.scalar_type() == at::kDouble && p_gc.dim() == 1 &&
                              p_gc.numel() == reduced_size(p_assembly),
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
        for (const auto &entry : p_assembly.m_loads)
        {
            const auto &load = entry.object();
            cached.insert(cached.end(), load.values().size(), load.kind() == LoadKind::body_force);
        }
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
            if (total.requires_grad())
            {
                const auto derivative = torch::autograd::grad({total}, {p_gc}, {adjoint}, true, false, true).front();
                if (derivative.defined())
                    rhs = rhs + derivative.detach();
            }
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

    Tensor StaticImplicitSolver::solve_adjoint(const AssemblySnapshot &p_assembly, const Tensor &p_gc,
                                               const Tensor &p_objective_gc) const
    {
        if (p_objective_gc.numel() != p_gc.numel())
            throw std::invalid_argument("Invalid objective coordinate gradient");
        const auto seed = p_objective_gc.contiguous();
        SparseSolver factor;
        factor.factorize(evaluate_tangent(p_assembly, p_gc).m_tangent);
        const Eigen::Map<const Vector> objective_gc(seed.const_data_ptr<double>(), seed.numel());
        const Vector adjoint = factor.solve_transposed(-objective_gc);
        return at::tensor(at::ArrayRef<double>(adjoint.data(), adjoint.size()), at::kDouble);
    }

    Tensor StaticImplicitSolver::get_sensitivity(
        const AssemblySnapshot &p_assembly, const Tensor &p_gc, const Tensor &p_objective_gc,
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

    void StaticImplicitSolver::print_iteration(int64_t p_iteration, double p_alpha, double p_total, double p_energy,
                                               double p_delta_energy, double p_error,
                                               const std::array<double, 4> &p_times)
    {
        const auto alpha = fixed_decimal(p_alpha), total = fixed_decimal(p_total);
        const auto energy = scientific_decimal(p_energy), delta = scientific_decimal(p_delta_energy);
        const auto error = scientific_decimal(p_error);
        const auto assemble = fixed_decimal(p_times[0]), linear = fixed_decimal(p_times[1]);
        const auto search = fixed_decimal(p_times[2]), step = fixed_decimal(p_times[3]);
        print_iteration_row(p_iteration, {
            {"iter", std::to_string(p_iteration), 8}, {"alpha", alpha, 8}, {"total", total, 8},
            {"energy", energy, 15}, {"delta_energy", delta, 15}, {"error", error, 15},
            {"Ktime", assemble, 10}, {"linear", linear, 10}, {"search", search, 10}, {"step", step, 10}});
        Logger::instance().write(
            TORCHFEA_LOG_DEBUG, log_name, "iter:", p_iteration, ", alpha:", alpha,
            ", total_time:", total, ", energy:", energy, ", delta_energy:", delta, ", error:", error,
            ", Ktime:", assemble, ", linear:", linear, ", search:", search, ", step:", step);
    }

    bool StaticImplicitSolver::solve_increment(AssemblyAnalysis &p_potential, Vector &p_gc, StaticResult &p_trial,
                                                    std::optional<std::reference_wrapper<std::ostream>> p_log) const
    {
        auto &logger = Logger::instance();
        SparseSolver linear_solver;
        int small_steps = 0;
        double previous_alpha = 0;
        const auto started = SolverClock::now();
        for (int iteration = 0; iteration <= m_max_iterations; ++iteration)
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

            if (m_strict_tolerance && error <= m_tolerance)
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
                m_strict_tolerance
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
                return error <= m_tolerance;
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
            if (!m_strict_tolerance &&
                ((step_length < m_tolerance && error < m_tolerance) || error < 1e-6))
                return true;
        }
        logger.write(TORCHFEA_LOG_WARNING, log_name, "maximum iteration reached");
        return false;
    }

    StaticResult StaticImplicitSolver::solve(AssemblyAnalysis &p_potential,
                                             std::optional<std::reference_wrapper<std::ostream>> p_log,
                                             const Vector &p_initial) const
    {
        auto &logger = Logger::instance();
        logger.write(TORCHFEA_LOG_INFO, log_name, "------------------------ FEA Start ------------------------");
        m_continuation.validate();
        if (!std::isfinite(m_tolerance) || m_tolerance <= 0 || m_max_iterations < 1)
            throw std::invalid_argument("Invalid static solve configuration");
        const auto started = SolverClock::now();
        const int count = p_potential.size();
        if (count == 0 || (p_initial.size() && p_initial.size() != count))
            throw std::invalid_argument("Invalid initial equilibrium coordinate count");
        Vector accepted = p_initial.size() ? p_initial : Vector::Zero(count);
        StaticResult result{};
        double factor = 0, increment = std::min(m_continuation.m_initial, m_continuation.m_maximum);
        int cutbacks = 0;
        // Scale continuous loads on each attempt; keep the last accepted coordinates and timings.
        while (factor < 1 - 1e-14)
        {
            const double trial_increment = std::min(increment, 1 - factor);
            const double target = factor + trial_increment;
            p_potential.set_load_factor(target);
            Vector trial = accepted;
            StaticResult step{};
            bool success = false;
            try
            {
                success = solve_increment(p_potential, trial, step, p_log);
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
        p_potential.set_load_factor(factor);
        logger.write(TORCHFEA_LOG_INFO, log_name, "total_iter:", result.m_iterations,
                     ", total_time:", fixed_decimal(elapsed(started, SolverClock::now())));
        auto state = p_potential.evaluate(accepted, true);
        result.m_energy = state.m_energy;
        result.m_residual = state.m_residual.lpNorm<Eigen::Infinity>();
        result.m_generalized_coordinates.assign(accepted.begin(), accepted.end());
        const auto displacement = p_potential.displacement(accepted).contiguous();
        result.m_displacement.resize(displacement.size(0));
        std::memcpy(result.m_displacement.data(), displacement.const_data_ptr<double>(),
                    displacement.nbytes());
        result.m_work_conditions = p_potential.work_conditions();
        result.m_total_time = elapsed(started, SolverClock::now());
        result.m_converged = factor >= 1 - 1e-14;
        result.m_load_factor = factor;
        logger.write(TORCHFEA_LOG_INFO, log_name, "max_error:", scientific_decimal(result.m_residual));
        logger.write(TORCHFEA_LOG_INFO, log_name, "------------------------ FEA Finished ------------------------");
        return result;
    }

    StaticResult StaticResult::load(const std::filesystem::path &p_path)
    {
        const Archive archive(p_path);
        StaticResult result{};
        result.m_generalized_coordinates = archive.read_array<double>("GC");
        result.m_displacement = archive.read_array<Point>("displacement");
        result.m_work_conditions.m_load_values = archive.read_array<double>("pressures");
        if (archive.contains("load_names"))
        {
            std::istringstream names(archive.read_bytes("load_names"));
            for (std::string name; names >> std::quoted(name);)
                result.m_work_conditions.m_load_names.push_back(name);
            if (result.m_work_conditions.m_load_names.size() != result.m_work_conditions.m_load_values.size())
                throw std::runtime_error("Invalid archived load names");
        }
        result.m_energy = archive.read_scalar<double>("energy");
        result.m_residual = archive.read_scalar<double>("residual");
        result.m_total_time = archive.read_scalar<double>("total_time");
        const auto converged = archive.read_bytes("converged");
        if (result.m_displacement.empty() || result.m_generalized_coordinates.empty() ||
            (converged != std::string(1, 1) && converged != std::string(1, 0)))
            throw std::runtime_error("Invalid native static result");
        result.m_converged = converged[0] != 0;
        if (archive.contains("load_factor"))
            result.m_load_factor = archive.read_scalar<double>("load_factor");
        for (size_t i = 0; i < result.m_time_items.size(); ++i)
        {
            const auto name = "timing_" + std::to_string(i);
            if (archive.contains(name))
                result.m_time_items[i] = archive.read_array<double>(name);
        }
        result.m_iterations = -1; // Earlier archives omitted the iteration count.
        if (archive.contains("iterations"))
        {
            result.m_iterations = archive.read_scalar<int32_t>("iterations");
        }
        return result;
    }

    void StaticResult::save(const std::filesystem::path &p_path,
                            const std::optional<ArchiveRecordInput> &p_record) const
    {
        Archive::Fields fields{
            {"GC", Archive::encode_array(std::span(m_generalized_coordinates))},
            {"displacement", Archive::encode_array(std::span(m_displacement))},
            {"iterations", Archive::encode_scalar(static_cast<int32_t>(m_iterations))},
            {"energy", Archive::encode_scalar(m_energy)},
            {"residual", Archive::encode_scalar(m_residual)},
            {"pressures", Archive::encode_array(std::span(m_work_conditions.m_load_values))},
            {"total_time", Archive::encode_scalar(m_total_time)},
            {"load_factor", Archive::encode_scalar(m_load_factor)},
            {"converged", Archive::encode_scalar(m_converged)}};
        for (size_t index = 0; index < m_time_items.size(); ++index)
            fields["timing_" + std::to_string(index)] = Archive::encode_array(std::span(m_time_items[index]));
        if (!m_work_conditions.m_load_names.empty())
        {
            std::ostringstream names;
            for (const auto &name : m_work_conditions.m_load_names)
                names << std::quoted(name) << '\n';
            fields["load_names"] = Archive::encode_bytes(names.str());
        }
        Archive::write(p_path, std::move(fields), p_record);
    }
} // namespace torchfea
