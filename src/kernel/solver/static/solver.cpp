#include "solver/static/solver.h"
#include "bindings/mesh_builder.h"

#include "model/assembly.h"
#include "solver/sparse_solver.h"
#include "utils/logger.h"
#include <ATen/core/grad_mode.h>
#include <torch/csrc/autograd/autograd.h>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace torchfea
{
    Serializable::Fields StaticImplicitSolver::_serialize() const
    {
        return {{"maximum_iteration", int64_t{this->m_maximum_iteration}}, {"tol_error", this->m_tol_error},
                {"_maximum_step_length", this->m_maximum_step_length},
                {"initial_increment", this->m_initial_increment}, {"maximum_increment", this->m_maximum_increment},
                {"minimum_increment", this->m_minimum_increment}, {"cutback_factor", this->m_cutback_factor},
                {"growth_factor", this->m_growth_factor}, {"maximum_cutbacks", int64_t{this->m_maximum_cutbacks}}};
    }

    void StaticImplicitSolver::validate() const
    {
        if (!(this->m_initial_increment > 0 && this->m_initial_increment <= 1 && this->m_minimum_increment > 0 && this->m_minimum_increment <= this->m_maximum_increment && this->m_maximum_increment <= 1 &&
              this->m_cutback_factor > 0 && this->m_cutback_factor < 1 && this->m_growth_factor >= 1 && this->m_maximum_cutbacks >= 0))
            throw std::invalid_argument("Invalid load continuation options");
    }

    namespace
    {
        constexpr auto log_name = "torchfea.solver.static.solver";

        /// Assembles the reduced residual and COO tangent at the given state.
        ///
        /// @param[in] p_assembly Geometry, constraints and loads of the analysis.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_RGC Optional full state used for the assembled response.
        /// @return Reduced residual, COO indices and tangent values.
        std::tuple<Tensor, Tensor, Tensor> evaluate_tangent(const Assembly &p_assembly, const Tensor &p_gc,
                                                          const Tensor &p_RGC = {})
        {
            auto potential = p_assembly.analysis_copy();
            potential.initialize_placed_mesh();
            TORCH_CHECK_VALUE(p_gc.device().is_cpu() && p_gc.scalar_type() == at::kDouble &&
                                  p_gc.dim() == 1 && p_gc.numel() == potential.size(),
                              "Invalid equilibrium coordinates");
            return potential.assemble_Stiffness_Matrix(p_gc, p_RGC);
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

    StaticResult StaticImplicitSolver::solve(Assembly &p_analysis, const Tensor &p_GC0,
                                             std::optional<std::reference_wrapper<std::ostream>> p_log) const
    {
        auto &logger = Logger::instance();
        logger.write(TORCHFEA_LOG_INFO, log_name, "------------------------ FEA Start ------------------------");
        this->validate();
        if (!std::isfinite(this->m_tol_error) || this->m_tol_error <= 0 || this->m_maximum_iteration < 1)
            throw std::invalid_argument("Invalid static solve configuration");
        const auto started = SolverClock::now();
        const at::NoGradGuard no_grad;
        const int count = p_analysis.size();
        if (count == 0 || (p_GC0.defined() && (p_GC0.dim() != 1 || p_GC0.numel() != count ||
                                             p_GC0.scalar_type() != at::kDouble)))
            throw std::invalid_argument("Invalid initial equilibrium coordinates");
        const auto options = at::TensorOptions().dtype(at::kDouble).device(p_analysis.m_device);
        auto accepted = p_GC0.defined() ? p_GC0.to(p_analysis.m_device).detach().clone() : p_analysis.generalized_coordinates().to(p_analysis.m_device).detach().clone();
        StaticResult result{};
        const double factor = this->_solve_with_cutback(p_analysis, accepted, result, p_log);
        p_analysis.set_load_factor(factor);
        logger.write(TORCHFEA_LOG_INFO, log_name, "total_iter:", result.m_iterations,
                     ", total_time:", BaseSolver::fixed_decimal(BaseSolver::elapsed(started, SolverClock::now())));
        result.m_energy = p_analysis.potential_energy(accepted).item<double>();
        result.m_residual = p_analysis.assemble_force(accepted).abs().max().item<double>();
        result.m_GC = accepted.detach().clone();
        p_analysis.set_generalized_coordinates(accepted);
        const auto displacement = p_analysis.displacement(accepted).cpu().contiguous();
        result.m_displacement.resize(displacement.size(0));
        std::memcpy(result.m_displacement.data(), displacement.const_data_ptr<double>(),
                    displacement.nbytes());
        result.m_work_conditions = p_analysis.work_conditions();
        result.m_total_time = BaseSolver::elapsed(started, SolverClock::now());
        result.m_converged = factor >= 1 - 1e-14;
        result.m_load_factor = factor;
        logger.write(TORCHFEA_LOG_INFO, log_name, "max_error:", BaseSolver::scientific_decimal(result.m_residual));
        logger.write(TORCHFEA_LOG_INFO, log_name, "------------------------ FEA Finished ------------------------");
        return result;
    }

    std::tuple<Tensor, Tensor, Tensor> StaticImplicitSolver::get_stiffness_matrix(const Assembly &p_assembly,
                                                                                  const Tensor &p_gc,
                                                                                  const Tensor &p_RGC) const
    {
        const auto [residual, indices, values] = evaluate_tangent(p_assembly, p_gc, p_RGC);
        return {residual.cpu(), indices.cpu(), values.cpu()};
    }

    Tensor StaticImplicitSolver::get_jacobian(const Assembly &p_assembly, const Tensor &p_gc,
                                              at::IntArrayRef p_columns,
                                              const std::function<Tensor(const Tensor &)> &p_solve) const
    {
        TORCH_CHECK_VALUE(p_gc.device().is_cpu() && p_gc.scalar_type() == at::kDouble && p_gc.dim() == 1,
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
        for (const auto &[name, load] : p_assembly.m_placed_loads)
            cached.insert(cached.end(), load->parameters().numel(), load->kind() == LoadKind::body_force);
        const auto effective = at::where(at::tensor(cached, at::kByte).to(at::kBool), loads.detach(), loads);
        auto assembly = p_assembly.analysis_copy();
        assembly.set_load_parameters(effective);
        assembly.initialize_placed_mesh(false);
        TORCH_CHECK_VALUE(p_gc.numel() == assembly.size(), "Invalid equilibrium coordinate count");
        const auto residual = assembly.assemble_force(gc);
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

        const at::NoGradGuard no_grad;
        SparseSolver solver;
        const auto [force, indices, values_at_equilibrium] = evaluate_tangent(p_assembly, p_gc);
        solver.factorize(at::sparse_coo_tensor(indices, values_at_equilibrium, {p_gc.numel(), p_gc.numel()},
                                               values_at_equilibrium.options().layout(at::kSparse)));
        for (int64_t col = 0; col < result.size(1); ++col)
            result.select(1, col).copy_(solver.solve(-result.select(1, col)));
        return result;
    }

    Tensor StaticImplicitSolver::solve_adjoint(const Assembly &p_assembly, const Tensor &p_gc,
                                               const Tensor &p_objective_gc) const
    {
        if (p_objective_gc.numel() != p_gc.numel())
            throw std::invalid_argument("Invalid objective coordinate gradient");
        const at::NoGradGuard no_grad;
        SparseSolver factor;
        const auto [force, indices, values] = evaluate_tangent(p_assembly, p_gc);
        factor.factorize(at::sparse_coo_tensor(indices, values, {p_gc.numel(), p_gc.numel()}, values.options().layout(at::kSparse)));
        return factor.solve(-p_objective_gc);
    }

    Tensor StaticImplicitSolver::get_sensitivity(
        const Assembly &p_assembly, const Tensor &p_gc, const Tensor &p_objective_gc,
        const Tensor &p_objective_design,
        const std::function<Tensor(const Tensor &)> &p_work_derivative) const
    {
        const auto adjoint = this->solve_adjoint(p_assembly, p_gc, p_objective_gc);
        const auto work_design = p_work_derivative(adjoint);
        if (!p_objective_design.defined())
            return work_design;
        if (work_design.sizes() != p_objective_design.sizes())
            throw std::invalid_argument("Inconsistent design gradient dimensions");
        return work_design + p_objective_design;
    }

    Tensor StaticImplicitSolver::get_jacobian_sensitivity(
        const Tensor &p_objective, const Tensor &p_design, const JacobianSensitivityStep &p_step,
        const std::function<Tensor(const Tensor &)> &p_solve) const
    {
        return this->get_jacobian_sensitivity_multistep(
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
            const auto [dx, dy] = StaticImplicitSolver::objective_partials(p_objective, step.m_gc, step.m_columns);
            const auto w0 = -p_solve(dx);
            const auto jacobian = step.m_columns.empty() ? dy : at::cat(step.m_columns, 1).detach();
            const auto w1 = p_solve(dy);
            const auto [load_work, rhs] =
                StaticImplicitSolver::jacobian_work(step.m_residual, step.m_gc, step.m_placed_loads, jacobian, w1);
            const auto correction = rhs.any().item<bool>() ? p_solve(rhs) : rhs;
            work = work + load_work + at::dot(w0 + correction, step.m_equilibrium_residual);
        }
        return StaticImplicitSolver::design_derivative(work, p_design);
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

    double StaticImplicitSolver::_solve_with_cutback(
        Assembly &p_analysis, Tensor &p_GC, StaticResult &p_result,
        std::optional<std::reference_wrapper<std::ostream>> p_log) const
    {
        auto &logger = Logger::instance();
        double factor = 0, increment = std::min(this->m_initial_increment, this->m_maximum_increment);
        int cutbacks = 0;
        p_analysis.set_load_factor(factor);
        // Scale continuous loads on each attempt; keep the last GC coordinates and timings.
        while (factor < 1 - 1e-14)
        {
            const double trial_increment = std::min(increment, 1 - factor);
            const double target = factor + trial_increment;
            p_analysis.set_load_factor(target);
            Tensor trial = p_GC.detach().clone();
            StaticResult step{};
            bool success = false;
            try
            {
                success = this->_solve_iteration(p_analysis, trial, step, p_log);
            }
            catch (const std::exception &error)
            {
                logger.write(TORCHFEA_LOG_WARNING, log_name, "load increment ", std::setprecision(6), target,
                             " failed: ", error.what());
            }
            p_result.m_iterations = step.m_iterations;
            if (success)
            {
                p_GC = trial.detach().clone();
                factor = target;
                p_result.m_time_items = std::move(step.m_time_items);
                increment = std::min(this->m_maximum_increment, trial_increment * this->m_growth_factor);
                continue;
            }
            p_analysis.set_load_factor(factor);
            if (++cutbacks >= this->m_maximum_cutbacks ||
                trial_increment <= this->m_minimum_increment * (1 + 1e-12))
            {
                logger.write(TORCHFEA_LOG_WARNING, log_name, "static solve stopped at load factor ",
                             std::setprecision(6), factor, " after ", cutbacks, " cutbacks");
                break;
            }
            increment = std::max(this->m_minimum_increment, trial_increment * this->m_cutback_factor);
        }
        return factor;
    }

    bool StaticImplicitSolver::_solve_iteration(Assembly &p_potential, Tensor &p_gc, StaticResult &p_trial,
                                                    std::optional<std::reference_wrapper<std::ostream>> p_log) const
    {
        auto &logger = Logger::instance();
        this->m_low_alpha_count = 0;
        this->m_iter_now = 0;
        auto dGC = at::zeros_like(p_gc);
        int small_steps = 0;
        double previous_alpha = 0;
        const auto started = SolverClock::now();
        for (int iteration = 0; iteration <= this->m_maximum_iteration; ++iteration)
        {
            const auto step_start = SolverClock::now();
            const auto [residual, indices, values] = p_potential.assemble_Stiffness_Matrix(p_gc);
            const auto initial_energy = p_potential.potential_energy(p_gc).item<double>();
            const auto assembled = SolverClock::now();
            const double error = residual.abs().max().item<double>();
            p_trial.m_iterations = ++this->m_iter_now;
            if (p_log)
                p_log->get() << std::setprecision(12) << "iteration " << iteration << "  energy "
                             << initial_energy << "  max|R| " << error << std::endl;
            if (!residual.isfinite().all().item<bool>() || !std::isfinite(initial_energy))
                throw std::runtime_error("Nonfinite equilibrium state");

            dGC = this->_solve_linear_equation(indices, values, -residual, previous_alpha, dGC);
            auto direction = dGC;
            const auto solved = SolverClock::now();
            const double step_length = direction.abs().max().item<double>();
            double slope = direction.dot(residual).item<double>();
            if (slope > 0)
            {
                logger.write(TORCHFEA_LOG_WARNING, log_name,
                             "the newton dirction is not the decrease direction");
                direction = -direction;
                slope = -slope;
            }
            auto [alpha, energy, trial] = this->_line_search(p_potential, p_gc, direction, initial_energy, slope);
            if (alpha < 1e-12)
                return error <= this->m_tol_error;
            previous_alpha = alpha;
            small_steps = alpha < 0.1 ? small_steps + 1 : std::max(0, small_steps - 5);
            if (small_steps > 10)
                return false;
            p_gc = std::move(trial);
            const auto finished = SolverClock::now();
            const std::array times{BaseSolver::elapsed(step_start, assembled), BaseSolver::elapsed(assembled, solved),
                                   BaseSolver::elapsed(solved, finished), BaseSolver::elapsed(step_start, finished)};
            for (size_t i = 0; i < times.size(); ++i)
                p_trial.m_time_items[std::array{"assemble", "linear", "line_search", "step"}[i]].push_back(times[i]);
            StaticImplicitSolver::print_iteration(iteration + 1, alpha, BaseSolver::elapsed(started, finished), energy,
                            energy - initial_energy, error, times);
            if ((step_length < this->m_tol_error && error < this->m_tol_error) || error < 1e-6)
                return true;
        }
        logger.write(TORCHFEA_LOG_WARNING, log_name, "maximum iteration reached");
        return false;
    }

    std::tuple<double, double, Tensor> StaticImplicitSolver::_line_search(
        Assembly &p_analysis, const Tensor &p_GC, const Tensor &p_direction, double p_initial_energy, double p_slope) const
    {
        double alpha = 1, energy = p_initial_energy;
        Tensor trial;
        const auto step_length = p_direction.abs().max().item<double>();
        TORCH_CHECK_VALUE(p_direction.isfinite().all().item<bool>(), "dGC has nan or inf");
        for (; alpha >= 1e-12; alpha *= 0.5)
        {
            trial = p_GC + alpha * p_direction;
            energy = p_analysis.potential_energy(trial).item<double>();
            if (std::isfinite(energy) && energy <= p_initial_energy + 0.3 * p_slope * alpha &&
                alpha * step_length <= this->m_maximum_step_length)
                break;
        }
        if (alpha < 1e-12)
            return {0., p_initial_energy, p_GC.detach().clone()};
        return {alpha, energy, trial.detach()};
    }

    Tensor StaticImplicitSolver::_solve_linear_equation(const Tensor &p_K_indices, const Tensor &p_K_values,
                                                         const Tensor &p_R, double p_alpha0, const Tensor &p_dGC0) const
    {
        const auto matrix_size = p_K_indices.numel() ? p_K_indices.max().item<int64_t>() + 1 : 0;
        TORCH_CHECK_VALUE(matrix_size == p_R.numel(), "Reduced stiffness matrix and residual have different dimensions: matrix=",
                          matrix_size, ", residual=", p_R.numel(), ". Check active constraints and boundary conditions.");
        const auto index = at::nonzero(p_K_indices[0].eq(p_K_indices[1])).flatten();
        auto diag = at::zeros_like(p_R).scatter_add(0, p_K_indices[0].index({index}), p_K_values.index({index})).abs().sqrt();
        diag.index_put_({diag.eq(0)}, 1.);
        auto K_values_preconditioned = p_K_values / diag.index({p_K_indices[0]});
        K_values_preconditioned = K_values_preconditioned / diag.index({p_K_indices[1]});
        const auto R_preconditioned = p_R / diag;
        const auto x0 = p_dGC0 * diag;
        this->m_low_alpha_count = p_alpha0 < 0.1 ? this->m_low_alpha_count + 1 : 0;
        const auto matrix = at::sparse_coo_tensor(p_K_indices, K_values_preconditioned,
                                                  {p_R.numel(), p_R.numel()}, p_K_values.options().layout(at::kSparse));
        Tensor dx;
        if (this->m_low_alpha_count > 5 || R_preconditioned.abs().max().item<double>() < 1e-2 || !p_K_values.is_cuda())
        {
            SparseSolver solver;
            solver.factorize(matrix);
            dx = solver.solve(R_preconditioned);
            this->m_low_alpha_count = 0;
        }
        else
            dx = SparseSolver::_solve_cg(matrix.to_sparse_csr(), R_preconditioned, x0,
                                         this->m_low_alpha_count > 0 ? 1e-5 : 1e-3,
                                         this->m_low_alpha_count > 0 ? 3000 : 1200);
        return dx.to(p_R.scalar_type()) / diag;
    }

    void StaticImplicitSolver::print_iteration(int64_t p_iteration, double p_alpha, double p_total, double p_energy,
                                               double p_delta_energy, double p_error,
                                               const std::array<double, 4> &p_times)
    {
        const auto alpha = BaseSolver::fixed_decimal(p_alpha), total = BaseSolver::fixed_decimal(p_total);
        const auto energy = BaseSolver::scientific_decimal(p_energy), delta = BaseSolver::scientific_decimal(p_delta_energy);
        const auto error = BaseSolver::scientific_decimal(p_error);
        const auto assemble = BaseSolver::fixed_decimal(p_times[0]), linear = BaseSolver::fixed_decimal(p_times[1]);
        const auto search = BaseSolver::fixed_decimal(p_times[2]), step = BaseSolver::fixed_decimal(p_times[3]);
        BaseSolver::print_iteration_row(p_iteration, {
            {"iter", std::to_string(p_iteration), 8}, {"alpha", alpha, 8}, {"total", total, 8},
            {"energy", energy, 15}, {"delta_energy", delta, 15}, {"error", error, 15},
            {"Ktime", assemble, 10}, {"linear", linear, 10}, {"search", search, 10}, {"step", step, 10}});
        Logger::instance().write(
            TORCHFEA_LOG_DEBUG, log_name, "iter:", p_iteration, ", alpha:", alpha,
            ", total_time:", total, ", energy:", energy, ", delta_energy:", delta, ", error:", error,
            ", Ktime:", assemble, ", linear:", linear, ", search:", search, ", step:", step);
    }
} // namespace torchfea
