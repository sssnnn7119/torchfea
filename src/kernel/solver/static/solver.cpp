#include "solver/static/solver.h"

#include "model/loads/continuous_load.h"
#include "detail/serialization.h"
#include "logging.h"

#include <torch/autograd.h>

#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>

#include <ranges>

namespace torchfea
{
    namespace
    {
        double seconds()
        {
            return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        }
    } // namespace
    StaticImplicitSolver::StaticImplicitSolver(const int64_t p_maximum_iteration, const double p_tol_error,
                                               const double p_initial_increment,
                                               const double p_maximum_increment,
                                               const double p_minimum_increment,
                                               const double p_cutback_factor, const double p_growth_factor,
                                               const int64_t p_maximum_cutbacks)
    {
        this->m_maximum_iteration = p_maximum_iteration;
        this->m_tol_error = p_tol_error;
        if (!(0 < p_initial_increment && p_initial_increment <= 1))
        {
            throw std::invalid_argument("initial_increment must be in (0, 1]");
        }
        if (!(0 < p_minimum_increment && p_minimum_increment <= p_maximum_increment &&
              p_maximum_increment <= 1))
        {
            throw std::invalid_argument("minimum_increment <= maximum_increment <= 1 must hold");
        }
        if (!(0 < p_cutback_factor && p_cutback_factor < 1))
        {
            throw std::invalid_argument("cutback_factor must be in (0, 1)");
        }
        if (p_growth_factor < 1)
        {
            throw std::invalid_argument("growth_factor must be >= 1");
        }
        if (p_maximum_cutbacks < 0)
        {
            throw std::invalid_argument("maximum_cutbacks must be non-negative");
        }
        this->m_initial_increment = p_initial_increment;
        this->m_maximum_increment = p_maximum_increment;
        this->m_minimum_increment = p_minimum_increment;
        this->m_cutback_factor = p_cutback_factor;
        this->m_growth_factor = p_growth_factor;
        this->m_maximum_cutbacks = p_maximum_cutbacks;
    }
    std::shared_ptr<StaticImplicitSolver> StaticImplicitSolver::_deserialize(const c10::IValue &p_data)
    {
        const auto fields = detail::payload(p_data).toGenericDict();
        auto solver = std::make_shared<StaticImplicitSolver>();
        if (detail::tag(p_data) != solver->_get_obj_name())
        {
            throw std::invalid_argument("Expected a serialized static implicit solver.");
        }
        const auto restore = [&fields]<typename T>(const char *p_key, T &p_setting) {
            if (fields.contains(p_key))
            {
                p_setting = Serializable::_deserialize_obj(fields.at(p_key)).toScalar().to<T>();
            }
        };
        restore("maximum_iteration", solver->m_maximum_iteration);
        restore("tol_error", solver->m_tol_error);
        restore("_maximum_step_length", solver->m_maximum_step_length);
        restore("initial_increment", solver->m_initial_increment);
        restore("maximum_increment", solver->m_maximum_increment);
        restore("minimum_increment", solver->m_minimum_increment);
        restore("cutback_factor", solver->m_cutback_factor);
        restore("growth_factor", solver->m_growth_factor);
        restore("maximum_cutbacks", solver->m_maximum_cutbacks);
        return solver;
    }
    std::string StaticImplicitSolver::get_linear_solver_backend() const
    {
        return this->m_linear_solver_backend;
    }

    std::shared_ptr<BaseResult> StaticImplicitSolver::solve(const torch::Tensor &p_GC0,
                                                            const bool p_need_jacobian)
    {
        const auto t0 = seconds();
        TORCH_CHECK(this->m_assembly, "Solver must be initialized before solve.");
        this->m_linear_solver_backend = "not_run";
        const auto GC0 = p_GC0.defined() ? p_GC0 : this->m_assembly->_RGC2GC(this->m_RGC);
        log_message(LogLevel::info, "------------------------ FEA Start ------------------------");
        auto solve_output = [&] {
            torch::NoGradGuard guard;
            return this->_solve_with_cutback(GC0, this->m_tol_error);
        }();
        const auto &[GC_final, total_time_iter, time_items, converged, load_factor] = solve_output;
        this->_set_continuation_factor(load_factor);
        this->m_GC = GC_final;
        this->m_RGC = this->m_assembly->refine_RGC(this->m_assembly->_GC2RGC(GC_final));
        const auto t2 = seconds();
        log_message(LogLevel::info, c10::str("total_iter:", this->m_iter_now, ", total_time:",
                                            std::fixed, std::setprecision(2), t2 - t0));
        const auto R = this->get_stiffness_matrix(GC_final)[0];
        log_message(LogLevel::info, c10::str("max_error:", std::scientific, std::setprecision(4),
                                            R.abs().max().item<double>()));
        log_message(LogLevel::info, "------------------------ FEA Finished ------------------------");
        auto fe_result = std::make_shared<StaticResult>(GC_final, this->m_assembly->get_work_conditions(),
                                                        std::map<std::string, torch::Tensor>{},
                                                        total_time_iter, time_items, converged);
        if (p_need_jacobian)
        {
            const auto jacobian = this->get_jacobian(*fe_result);
            fe_result->m_jacobian = jacobian;
        }
        return fe_result;
    }
    torch::Tensor StaticImplicitSolver::get_total_energy(const torch::Tensor &p_GC_now) const
    {
        return this->m_assembly->_total_Potential_Energy({}, p_GC_now);
    }
    std::array<torch::Tensor, 3> StaticImplicitSolver::get_stiffness_matrix(
        const torch::Tensor &p_GC_now) const
    {
        return this->m_assembly->assemble_Stiffness_Matrix({}, p_GC_now);
    }
    void StaticImplicitSolver::_set_continuation_factor(const double p_factor)
    {
        for (const auto &load : this->m_assembly->m_loads | std::views::values)
        {
            if (const auto continuous = std::dynamic_pointer_cast<ContinuousLoad>(load))
            {
                continuous->set_continuation_factor(p_factor);
            }
        }
    }
    std::tuple<torch::Tensor, double, std::map<std::string, std::vector<double>>, bool, double>
    StaticImplicitSolver::_solve_with_cutback(const torch::Tensor &p_GC, const double p_tol_error)
    {
        const auto t00 = seconds();
        auto GC_accepted = p_GC.detach().clone();
        double accepted_factor = 0.;
        auto increment = std::min(this->m_initial_increment, this->m_maximum_increment);
        int64_t cutback_count = 0;
        std::map<std::string, std::vector<double>> last_accepted_time_items{
            {"assemble", {}}, {"linear", {}}, {"line_search", {}}, {"step", {}}};
        this->_set_continuation_factor(accepted_factor);
        while (accepted_factor < 1. - 1e-14)
        {
            const auto trial_increment = std::min(increment, 1. - accepted_factor);
            const auto trial_factor = accepted_factor + trial_increment;
            this->_set_continuation_factor(trial_factor);
            torch::Tensor GC_trial;
            double _trial_total_time;
            std::map<std::string, std::vector<double>> trial_items;
            bool trial_converged;
            bool failure;
            try
            {
                std::tie(GC_trial, _trial_total_time, trial_items, trial_converged) =
                    this->_solve_iteration(GC_accepted, p_tol_error);
                failure = !trial_converged;
            }
            catch (const std::exception &exc)
            {
                if (!dynamic_cast<const c10::Error *>(&exc) &&
                    !dynamic_cast<const std::runtime_error *>(&exc) &&
                    !dynamic_cast<const std::invalid_argument *>(&exc))
                {
                    throw;
                }
                log_message(LogLevel::warning, c10::str("load increment ", trial_factor, " failed: ", exc.what()));
                GC_trial = GC_accepted;
                for (const auto &[key, _] : last_accepted_time_items)
                {
                    trial_items[key] = {};
                }
                failure = true;
            }
            if (!failure)
            {
                GC_accepted = GC_trial.detach().clone();
                accepted_factor = trial_factor;
                last_accepted_time_items = trial_items;
                increment = std::min(this->m_maximum_increment, trial_increment * this->m_growth_factor);
                continue;
            }
            this->_set_continuation_factor(accepted_factor);
            ++cutback_count;
            if (cutback_count >= this->m_maximum_cutbacks ||
                trial_increment <= this->m_minimum_increment * (1. + 1e-12))
            {
                log_message(LogLevel::warning, c10::str("Static solve stopped at load factor ", accepted_factor,
                                                        " after ", cutback_count, " cutbacks"));
                return {GC_accepted, seconds() - t00, last_accepted_time_items, false, accepted_factor};
            }
            increment = std::max(this->m_minimum_increment, trial_increment * this->m_cutback_factor);
        }
        this->_set_continuation_factor(accepted_factor);
        return {GC_accepted, seconds() - t00, last_accepted_time_items, true, accepted_factor};
    }
    std::tuple<double, torch::Tensor, torch::Tensor> StaticImplicitSolver::_line_search(
        const torch::Tensor &p_GC0, torch::Tensor p_dGC, const torch::Tensor &p_R,
        const torch::Tensor &p_energy0) const
    {
        double alpha = 1.;
        [[maybe_unused]] constexpr double beta = std::numeric_limits<double>::infinity();
        constexpr double c1 = .3;
        [[maybe_unused]] constexpr double c2 = .4;
        [[maybe_unused]] const auto dGC0 = p_dGC.clone();
        auto deltaE = (p_dGC * p_R).sum();
        if (deltaE.item<double>() > 0)
        {
            p_dGC = -p_dGC;
            deltaE = -deltaE;
            log_message(LogLevel::warning, "Newton direction is not a descent direction");
        }
        if (torch::isnan(p_dGC).sum().item<int64_t>() > 0 || torch::isinf(p_dGC).sum().item<int64_t>() > 0)
        {
            throw std::invalid_argument("dGC has nan or inf");
        }
        int64_t loopc2 = 0;
        torch::Tensor GCnew;
        torch::Tensor energy_new;
        while (true)
        {
            GCnew = p_GC0 + alpha * p_dGC;
            energy_new = this->get_total_energy(GCnew);
            if (energy_new.isnan().item<bool>() || energy_new.isinf().item<bool>() ||
                (energy_new > p_energy0 + c1 * deltaE * alpha).item<bool>() ||
                (alpha * p_dGC).abs().max().item<double>() > this->m_maximum_step_length)
            {
                alpha = .5 * alpha;
                if (alpha < 1e-12)
                {
                    alpha = 0.;
                    GCnew = p_GC0.clone();
                    energy_new = p_energy0;
                    break;
                }
            }
            else
            {
                break;
            }
            ++loopc2;
        }
        return {alpha, GCnew.detach(), energy_new.detach()};
    }
    std::tuple<torch::Tensor, double, std::map<std::string, std::vector<double>>, bool> StaticImplicitSolver::
        _solve_iteration(torch::Tensor p_GC, const double p_tol_error)
    {
        double total_time = 0.;
        std::map<std::string, std::vector<double>> time_items{
            {"assemble", {}}, {"linear", {}}, {"line_search", {}}, {"step", {}}};
        this->m_iter_now = 0;
        const auto t00 = seconds();
        std::vector<torch::Tensor> energy{this->get_total_energy(p_GC)};
        auto dGC = torch::zeros_like(p_GC);
        int64_t low_alpha = 0;
        double alpha = 0.;
        this->m_low_alpha_count = 0;
        while (true)
        {
            if (this->m_iter_now > this->m_maximum_iteration)
            {
                log_message(LogLevel::warning, "Maximum Newton iteration count reached");
                return {p_GC, seconds() - t00, time_items, false};
            }
            const auto t1 = seconds();
            const auto [R, K_indices, K_values] = this->get_stiffness_matrix(p_GC);
            ++this->m_iter_now;
            const auto t2 = seconds();
            dGC = this->_solve_linear_equation(K_indices, K_values, -R, this->m_iter_now, alpha, dGC,
                                               p_tol_error)
                      .flatten();
            const auto t3 = seconds();
            torch::Tensor GCnew;
            torch::Tensor energynew;
            std::tie(alpha, GCnew, energynew) = this->_line_search(p_GC, dGC, R, energy.back());
            if (alpha == 0 && R.abs().max().item<double>() > p_tol_error)
            {
                return {p_GC, seconds() - t00, time_items, false};
            }
            if (alpha == 0)
            {
                break;
            }
            if (alpha < .1)
            {
                ++low_alpha;
            }
            else
            {
                low_alpha -= 5;
                low_alpha = std::max<int64_t>(low_alpha, 0);
            }
            if (low_alpha > 10)
            {
                return {p_GC, seconds() - t00, time_items, false};
            }
            p_GC = GCnew;
            energynew = this->get_total_energy(p_GC);
            energy.push_back(energynew);
            const auto t4 = seconds();
            const auto current_energy = energy.back().item<double>();
            const auto delta_energy = current_energy - energy[energy.size() - 2].item<double>();
            const auto error = R.abs().max().item<double>();
            if (this->m_iter_now > 1)
            {
                std::cout << "\033[1A\033[1A\033[K";
            }
            std::ostringstream row;
            row << std::setw(8) << this->m_iter_now << std::fixed << std::setprecision(2)
                << std::setw(8) << alpha << std::setw(8) << t4 - t00 << std::scientific << std::setprecision(4)
                << std::setw(15) << current_energy << std::setw(15) << delta_energy << std::setw(15) << error
                << std::fixed << std::setprecision(2) << std::setw(10) << t2 - t1 << std::setw(10) << t3 - t2
                << std::setw(10) << t4 - t3 << std::setw(10) << t4 - t1
                << std::setw(10) << this->m_linear_solver_backend;
            std::cout << "    iter   alpha   total         energy   delta_energy          error"
                         "     Ktime    linear    search      step   backend\n"
                      << row.str() << '\n' << std::flush;
            time_items["assemble"].push_back(t2 - t1);
            time_items["linear"].push_back(t3 - t2);
            time_items["line_search"].push_back(t4 - t3);
            time_items["step"].push_back(t4 - t1);
            log_message(LogLevel::debug, c10::str("iter:", this->m_iter_now, std::fixed, std::setprecision(2),
                ", alpha:", alpha, ", total_time:", t4 - t00, std::scientific, std::setprecision(4),
                ", energy:", current_energy, ", delta_energy:", delta_energy, ", error:", error,
                std::fixed, std::setprecision(2), ", Ktime:", t2 - t1, ", linear:", t3 - t2,
                ", search:", t4 - t3, ", step:", t4 - t1, ", backend:", this->m_linear_solver_backend));
            if ((dGC.abs().max().item<double>() < p_tol_error &&
                 R.abs().max().item<double>() < p_tol_error) ||
                R.abs().max().item<double>() < 1e-6)
            {
                break;
            }
        }
        total_time = seconds() - t00;
        return {p_GC, total_time, time_items, true};
    }
    torch::Tensor StaticImplicitSolver::_solve_linear_equation(const torch::Tensor &p_K_indices,
                                                               const torch::Tensor &p_K_values,
                                                               const torch::Tensor &p_R,
                                                               const int64_t p_iter_now,
                                                               std::optional<double> p_alpha0,
                                                               torch::Tensor p_dGC0, const double p_tol_error)
    {
        if (!p_dGC0.defined())
        {
            p_dGC0 = torch::zeros_like(p_R);
        }
        if (!p_alpha0)
        {
            p_alpha0 = 1e-10;
        }
        const auto matrix_size = p_K_indices.numel() ? p_K_indices.max().item<int64_t>() + 1 : 0;
        if (matrix_size != p_R.numel())
        {
            throw std::invalid_argument(c10::str(
                "Reduced stiffness matrix and residual have different dimensions: matrix=", matrix_size,
                ", residual=", p_R.numel(), ". Check active constraints and boundary conditions."));
        }
        const auto index = torch::where(p_K_indices[0] == p_K_indices[1])[0];
        auto diag = torch::zeros_like(p_R)
                        .scatter_add(0, p_K_indices[0].index({index}), p_K_values.index({index}))
                        .abs()
                        .sqrt();
        diag.index_put_({diag == 0}, 1.);
        auto K_values_preconditioned = p_K_values / diag.index({p_K_indices[0]});
        K_values_preconditioned = K_values_preconditioned / diag.index({p_K_indices[1]});
        const auto R_preconditioned = p_R / diag;
        const auto x0 = p_dGC0 * diag;
        if (*p_alpha0 < .1)
        {
            ++this->m_low_alpha_count;
        }
        else
        {
            this->m_low_alpha_count = 0;
        }
        torch::Tensor dx;
        if (this->m_low_alpha_count > 5 || R_preconditioned.abs().max().item<double>() < .01 ||
            K_values_preconditioned.device().is_cpu())
        {
            auto solver = SparseSolver::from_coo(p_K_indices, K_values_preconditioned, p_R.numel());
            dx = solver.solve(R_preconditioned);
            this->m_linear_solver_backend = solver.get_backend();
            this->m_low_alpha_count = 0;
        }
        else
        {
            const auto [tol, max_iter] =
                this->m_low_alpha_count > 0 ? std::pair{1e-5, 3000} : std::pair{1e-3, 1200};
            auto solver = SparseSolver::from_coo(p_K_indices, K_values_preconditioned, p_R.numel(), "cg");
            dx = solver.solve(R_preconditioned, x0, tol, max_iter);
            this->m_linear_solver_backend = solver.get_backend();
        }
        const auto result = dx.to(p_R.scalar_type()) / diag;
        return result;
    }
} // namespace torchfea
