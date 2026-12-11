#include "solver/sparse_solver.h"
#include "solver/static/solver.h"

#include "logging.h"

#include <c10/core/DeviceGuard.h>
#include <c10/core/StreamGuard.h>
#include <condition_variable>
#include <set>
#include <thread>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace torchfea
{
    namespace
    {
        /// Numeric fields of the original Newton progress row, measured in seconds and model energy units.
        struct IterationLogRow
        {
            int64_t m_iteration;     ///< Current Newton assembly iteration, starting at one.
            double m_alpha;          ///< Accepted backtracking multiplier.
            double m_total_time;     ///< Elapsed wall time of the current increment trial, in seconds.
            double m_energy;         ///< Potential energy after the accepted update.
            double m_delta_energy;   ///< Change in potential energy during this update.
            double m_error;          ///< Maximum residual magnitude before this update.
            double m_assembly_time;  ///< Residual and tangent assembly time, in seconds.
            double m_linear_time;    ///< Linear factorization and solve time, in seconds.
            double m_search_time;    ///< Descent checks and backtracking time, in seconds.
            double m_step_time;      ///< Complete Newton update time, in seconds.
            std::string m_backend;   ///< Actual sparse linear solver backend.
        };

        /// Reads the monotonic clock used by the previous solver's elapsed-time measurements.
        ///
        /// @return Monotonic time in seconds.
        double seconds()
        {
            return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        }

        /// Prints the original progress table and writes its original detailed DEBUG record.
        ///
        /// @param[in] p_label Work condition and device for concurrent workers.
        /// @param[in] p_row Numeric values and backend of one accepted Newton update.
        void log_iteration(const std::string &p_label, const IterationLogRow &p_row)
        {
            static std::mutex output_mutex;
            const std::lock_guard lock(output_mutex);
            if (!p_label.empty())
            {
                std::cout << p_label << '\n';
            }
            else if (p_row.m_iteration > 1)
            {
                std::cout << "\033[1A\033[1A\033[K";
            }
            std::ostringstream row;
            row << std::setw(8) << p_row.m_iteration << std::fixed << std::setprecision(2) << std::setw(8)
                << p_row.m_alpha << std::setw(8) << p_row.m_total_time << std::scientific
                << std::setprecision(4) << std::setw(15) << p_row.m_energy << std::setw(15)
                << p_row.m_delta_energy << std::setw(15) << p_row.m_error << std::fixed
                << std::setprecision(2) << std::setw(10) << p_row.m_assembly_time << std::setw(10)
                << p_row.m_linear_time << std::setw(10) << p_row.m_search_time << std::setw(10)
                << p_row.m_step_time << std::setw(10) << p_row.m_backend;
            std::cout << "    iter   alpha   total         energy   delta_energy          error"
                         "     Ktime    linear    search      step   backend\n"
                      << row.str() << '\n'
                      << std::flush;
            log_message(LogLevel::debug,
                        c10::str(p_label.empty() ? "" : p_label + " ", "iter:", p_row.m_iteration, std::fixed,
                                 std::setprecision(2), ", alpha:", p_row.m_alpha,
                                 ", total_time:", p_row.m_total_time, std::scientific, std::setprecision(4),
                                 ", energy:", p_row.m_energy, ", delta_energy:", p_row.m_delta_energy,
                                 ", error:", p_row.m_error, std::fixed, std::setprecision(2),
                                 ", Ktime:", p_row.m_assembly_time, ", linear:", p_row.m_linear_time,
                                 ", search:", p_row.m_search_time, ", step:", p_row.m_step_time,
                                 ", backend:", p_row.m_backend));
        }
    }  // namespace

    StaticImplicitSolver::StaticImplicitSolver(StaticOptions p_options) : m_options(p_options)
    {
        TORCH_CHECK(p_options.m_maximum_iteration > 0 && p_options.m_tolerance > 0 &&
                        0 < p_options.m_minimum_increment &&
                        p_options.m_minimum_increment <= p_options.m_maximum_increment &&
                        0 < p_options.m_initial_increment && p_options.m_initial_increment <= 1 &&
                        p_options.m_maximum_increment <= 1 && 0 < p_options.m_cutback_factor &&
                        p_options.m_cutback_factor < 1 && p_options.m_growth_factor >= 1 &&
                        p_options.m_maximum_cutbacks >= 0,
                    "Invalid static options.");
    }
    std::string StaticImplicitSolver::get_linear_solver_backend() const
    {
        return this->m_linear_solver_backend;
    }
    std::vector<std::string> StaticImplicitSolver::get_step_names() const
    {
        std::vector<std::string> names;
        for (const auto &step : this->m_steps)
        {
            names.push_back(step.m_name);
        }
        return names;
    }
    std::optional<std::string> StaticImplicitSolver::get_parent(const std::string &p_name) const
    {
        const auto parent = this->m_parents.at(this->m_indices.at(p_name));
        return parent ? std::optional<std::string>(this->m_steps.at(*parent).m_name) : std::nullopt;
    }
    void StaticImplicitSolver::add_step(WorkCondition p_step, std::optional<std::string> p_parent)
    {
        TORCH_CHECK(!p_step.m_name.empty() && !this->m_indices.contains(p_step.m_name),
                    "Missing or duplicate step name.");
        std::optional<size_t> parent;
        if (p_parent)
        {
            parent = this->m_indices.at(*p_parent);
        }
        else if (!this->m_steps.empty())
        {
            parent = this->m_steps.size() - 1;
        }
        p_step.m_gc = torch::Tensor{};
        p_step.m_result = {};
        this->m_indices.emplace(p_step.m_name, this->m_steps.size());
        this->m_steps.push_back(std::move(p_step));
        this->m_parents.push_back(parent);
    }
    const WorkCondition &StaticImplicitSolver::get_step(const std::string &p_name) const
    {
        return this->m_steps.at(this->m_indices.at(p_name));
    }
    bool StaticImplicitSolver::_iterate(const AssemblyRuntime &p_runtime, torch::Tensor &p_gc,
                                        IterationState &p_state)
    {
        p_state.m_iter_now = 0;
        const auto start = seconds();
        if (p_gc.numel() == 0)
        {
            return true;
        }
        auto energy = p_runtime.total_potential_energy(p_gc);
        auto direction = torch::zeros_like(p_gc);
        int64_t low_alpha = 0;
        double alpha = 0.;
        p_state.m_low_alpha_count = 0;
        while (true)
        {
            if (p_state.m_iter_now > this->m_options.m_maximum_iteration)
            {
                log_message(LogLevel::warning, "Maximum Newton iteration count reached");
                return false;
            }
            const auto t1 = seconds();
            const auto system = p_runtime.assemble_gc_system(p_gc);
            ++p_state.m_iter_now;
            const auto t2 = seconds();
            direction = this->_solve_linear_equation(p_state, system.m_indices, system.m_values,
                                                     -system.m_force, alpha, direction)
                            .flatten();
            const auto t3 = seconds();
            torch::Tensor next_gc, next_energy;
            std::tie(alpha, next_gc, next_energy) =
                this->_line_search(p_runtime, p_gc, direction, system.m_force, energy);
            const auto error = system.m_force.abs().max().item<double>();
            if (alpha == 0.)
            {
                return error <= this->m_options.m_tolerance;
            }
            low_alpha = alpha < .1 ? low_alpha + 1 : std::max<int64_t>(low_alpha - 5, 0);
            if (low_alpha > 10)
            {
                return false;
            }
            p_gc = next_gc;
            next_energy = p_runtime.total_potential_energy(p_gc);
            const auto t4 = seconds();
            log_iteration(p_state.m_label, {p_state.m_iter_now, alpha, t4 - start, next_energy.item<double>(),
                                            next_energy.item<double>() - energy.item<double>(), error,
                                            t2 - t1, t3 - t2, t4 - t3, t4 - t1, p_state.m_backend});
            energy = next_energy;
            if ((direction.abs().max().item<double>() < this->m_options.m_tolerance &&
                 error < this->m_options.m_tolerance) ||
                error < 1e-6)
            {
                return true;
            }
        }
    }
    torch::Tensor
    StaticImplicitSolver::_solve_linear_equation(IterationState &p_state, const torch::Tensor &p_K_indices,
                                                 const torch::Tensor &p_K_values, const torch::Tensor &p_R,
                                                 const double p_alpha0, const torch::Tensor &p_dGC0)
    {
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
        if (p_alpha0 < .1)
        {
            ++p_state.m_low_alpha_count;
        }
        else
        {
            p_state.m_low_alpha_count = 0;
        }
        torch::Tensor dx;
        if (p_state.m_low_alpha_count > 5 || R_preconditioned.abs().max().item<double>() < .01 ||
            K_values_preconditioned.device().is_cpu())
        {
            auto solver = SparseSolver::from_coo(p_K_indices, K_values_preconditioned, p_R.numel());
            dx = solver.solve(R_preconditioned);
            p_state.m_backend = solver.get_backend();
            p_state.m_low_alpha_count = 0;
        }
        else
        {
            const auto [tol, max_iter] =
                p_state.m_low_alpha_count > 0 ? std::pair{1e-5, 3000} : std::pair{1e-3, 1200};
            auto solver = SparseSolver::from_coo(p_K_indices, K_values_preconditioned, p_R.numel(), "cg");
            dx = solver.solve(R_preconditioned, x0, tol, max_iter);
            p_state.m_backend = solver.get_backend();
        }
        const auto result = dx.to(p_R.scalar_type()) / diag;
        return result;
    }
    std::tuple<double, torch::Tensor, torch::Tensor>
    StaticImplicitSolver::_line_search(const AssemblyRuntime &p_runtime, const torch::Tensor &p_GC0,
                                       torch::Tensor p_dGC, const torch::Tensor &p_R,
                                       const torch::Tensor &p_energy0) const
    {
        double alpha = 1.;
        constexpr double c1 = .3;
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
        torch::Tensor GCnew;
        torch::Tensor energy_new;
        while (true)
        {
            GCnew = p_GC0 + alpha * p_dGC;
            energy_new = p_runtime.total_potential_energy(GCnew);
            if (energy_new.isnan().item<bool>() || energy_new.isinf().item<bool>() ||
                (energy_new > p_energy0 + c1 * deltaE * alpha).item<bool>() ||
                (alpha * p_dGC).abs().max().item<double>() > 1e10)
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
        }
        return {alpha, GCnew.detach(), energy_new.detach()};
    }
    StaticResult StaticImplicitSolver::_solve_step(AssemblyRuntime &p_runtime, const size_t p_index,
                                                   const torch::Tensor &p_initial)
    {
        const auto start = seconds();
        const auto &step = this->m_steps[p_index];
        const auto parent = this->m_parents[p_index] ? &this->m_steps.at(*this->m_parents[p_index]) : nullptr;
        if (this->m_steps.size() > 1)
        {
            log_message(LogLevel::info, c10::str("work_condition:", step.m_name,
                                                 ", parent:", parent ? parent->m_name : "root"));
        }
        StaticResult result;
        IterationState state;
        if (this->m_options.m_worker_devices.size() > 1)
        {
            state.m_label = c10::str(step.m_name, " [", p_runtime.get_device(), "]");
        }
        result.m_gc = p_initial.detach().to(p_runtime.get_device(), p_initial.scalar_type(), false, true);
        auto increment = std::min(this->m_options.m_initial_increment, this->m_options.m_maximum_increment);
        int cutbacks = 0;
        while (result.m_factor < 1. - 1e-14)
        {
            const auto trial_increment = std::min(increment, 1. - result.m_factor);
            const auto trial_factor = result.m_factor + trial_increment;
            p_runtime.apply(parent, step, trial_factor);
            auto gc = result.m_gc;
            bool accepted = false;
            try
            {
                accepted = this->_iterate(p_runtime, gc, state);
            }
            catch (const std::exception &error)
            {
                if (!dynamic_cast<const c10::Error *>(&error) &&
                    !dynamic_cast<const std::runtime_error *>(&error) &&
                    !dynamic_cast<const std::invalid_argument *>(&error))
                {
                    throw;
                }
                log_message(LogLevel::warning,
                            c10::str("load increment ", trial_factor, " failed: ", error.what()));
            }
            if (accepted)
            {
                result.m_gc = gc.detach().clone();
                result.m_factor = trial_factor;
                increment = std::min(this->m_options.m_maximum_increment,
                                     trial_increment * this->m_options.m_growth_factor);
            }
            else
            {
                p_runtime.apply(parent, step, result.m_factor);
                if (++cutbacks >= this->m_options.m_maximum_cutbacks ||
                    trial_increment <= this->m_options.m_minimum_increment * (1. + 1e-12))
                {
                    log_message(LogLevel::warning,
                                c10::str("Static solve stopped at load factor ", result.m_factor, " after ",
                                         cutbacks, " cutbacks"));
                    break;
                }
                increment = std::max(this->m_options.m_minimum_increment,
                                     trial_increment * this->m_options.m_cutback_factor);
            }
        }
        p_runtime.apply(parent, step, result.m_factor);
        result.m_converged = result.m_factor >= 1. - 1e-14;
        log_message(LogLevel::info, c10::str("total_iter:", state.m_iter_now, ", total_time:", std::fixed,
                                             std::setprecision(2), seconds() - start));
        double error = 0.;
        if (result.m_gc.numel())
        {
            error = p_runtime.assemble_gc_force(result.m_gc).abs().max().item<double>();
        }
        log_message(LogLevel::info, c10::str("max_error:", std::scientific, std::setprecision(4), error));
        result.m_backend = state.m_backend;
        return result;
    }
    std::vector<StaticResult> StaticImplicitSolver::solve(Assembly &p_assembly,
                                                          const torch::Tensor &p_gc0)
    {
        TORCH_CHECK(!this->m_steps.empty(), "Define a root work condition first.");
        // Prepare geometry and solve equilibrium without recording an autograd graph.
        // Sensitivity builds its own graph after the selected step has converged.
        const torch::NoGradGuard numeric_phase;
        this->m_assembly = nullptr;
        // Each entry selects a device for one worker. The first worker on a device prepares
        // the assembly and its referenced Parts, including their element runtimes. Additional
        // workers on that device share the geometry and keep independent load state.
        const auto &configured = this->m_options.m_worker_devices;
        const auto devices = configured.empty() ? std::vector<torch::Device>{p_assembly.m_default_device} : configured;
        std::unordered_map<torch::Device, AssemblyRuntime *> prepared;
        std::vector<c10::Stream> streams;
        std::vector<AssemblyRuntime *> contexts;
        std::vector<std::unique_ptr<AssemblyRuntime>> extra_contexts;
        for (const auto requested : devices)
        {
            const auto device = runtime_device(requested);
            const auto existing = prepared.find(device);
            if (existing == prepared.end())
            {
                auto &slot = p_assembly._set_runtime(std::make_unique<AssemblyRuntime>(p_assembly, device));
                prepared.emplace(device, &slot);
                contexts.push_back(&slot);
                if (!device.is_cpu())
                {
                    streams.push_back(c10::impl::VirtualGuardImpl(device.type()).getStream(device));
                }
            }
            else
            {
                extra_contexts.push_back(std::make_unique<AssemblyRuntime>(*existing->second));
                contexts.push_back(extra_contexts.back().get());
            }
        }
        const auto initial = p_gc0.defined() ? p_gc0 : contexts.front()->get_initial_gc();
        TORCH_CHECK(initial.dim() == 1 && initial.scalar_type() == torch::kDouble &&
                        initial.numel() == contexts.front()->m_state->m_free.numel(),
                    "Invalid root displacement vector.");
        if (!initial.is_cpu() && !prepared.contains(initial.device()))
        {
            streams.push_back(
                c10::impl::VirtualGuardImpl(initial.device().type()).getStream(initial.device()));
        }
        // Complete caller-stream preparation before concurrent CUDA streams read the shared tensors.
        if (contexts.size() > 1)
        {
            for (const auto stream : streams)
            {
                stream.synchronize();
            }
        }
        // Build the task tree from parent indices. Only roots are ready initially.
        // Each step has a fixed result slot, regardless of which worker finishes first.
        const auto count = this->m_steps.size();
        std::vector<StaticResult> results(count);
        std::vector<std::vector<size_t>> children(count);
        std::set<size_t> ready;
        for (size_t i = 0; i < count; ++i)
        {
            if (const auto parent = this->m_parents[i])
            {
                children[*parent].push_back(i);
            }
            else
            {
                ready.insert(i);
            }
        }

        size_t remaining = count;
        std::mutex mutex;
        std::condition_variable changed;
        std::exception_ptr failure;
        /// Runs ready work on one bound device and releases children after their parent finishes.
        /// @param[in,out] p_context Worker-owned load state.
        const auto run = [&](AssemblyRuntime &p_context)
        {
            std::optional<c10::Stream> worker_stream;
            try
            {
                const torch::NoGradGuard worker_phase;
                const c10::DeviceGuard device_guard(p_context.get_device());
                const c10::MultiStreamGuard caller_streams(streams);
                if (contexts.size() > 1 && p_context.get_device().is_cuda())
                {
                    const c10::impl::VirtualGuardImpl impl(p_context.get_device().type());
                    worker_stream = impl.getStreamFromGlobalPool(p_context.get_device());
                }
                const c10::OptionalStreamGuard stream_guard(worker_stream);
                while (true)
                {
                    size_t i;
                    {
                        // Claim one ready step under the queue lock, then release the lock for the solve.
                        std::unique_lock lock(mutex);
                        changed.wait(lock,
                                     [&]
                                     {
                                         return failure || !remaining || !ready.empty();
                                     });
                        if (failure || !remaining)
                        {
                            return;
                        }
                        i = *ready.begin();
                        ready.erase(ready.begin());
                    }
                    // Roots start at the initial displacement. Children start at their parent's equilibrium.
                    // For each increment, _solve_step applies the interpolated work condition to all
                    // loads in this worker context before running Newton iterations.
                    const auto parent = this->m_parents[i];
                    if (!parent || results[*parent].m_converged)
                    {
                        results[i] =
                            this->_solve_step(p_context, i, parent ? results[*parent].m_gc : initial);
                    }
                    else
                    {
                        log_message(LogLevel::warning,
                                    c10::str("Work condition ", this->m_steps[i].m_name,
                                             " skipped because parent ", this->m_steps[*parent].m_name,
                                             " did not converge"));
                    }
                    if (worker_stream)
                    {
                        // Publish only completed displacements to children running on other streams.
                        worker_stream->synchronize();
                    }
                    {
                        const std::lock_guard lock(mutex);
                        // Queue children even after failure to converge: each child checks its parent
                        // and propagates the skip to its own descendants. Other branches can continue.
                        ready.insert(children[i].begin(), children[i].end());
                        --remaining;
                    }
                    changed.notify_all();
                }
            }
            catch (...)
            {
                {
                    const std::lock_guard lock(mutex);
                    if (!failure)
                    {
                        failure = std::current_exception();
                    }
                }
                changed.notify_all();
                if (worker_stream)
                {
                    try
                    {
                        worker_stream->synchronize();
                    }
                    catch (...)
                    {
                        // The scheduling thread rethrows the first worker failure after joining the pool.
                    }
                }
            }
        };
        log_message(LogLevel::info, "------------------------ FEA Start ------------------------");
        if (contexts.size() == 1)
        {
            run(*contexts.front());
        }
        else
        {
            // Leaving this scope joins every worker before the solver reads the results.
            std::vector<std::jthread> workers;
            for (auto &context : contexts)
            {
                workers.emplace_back(run, std::ref(*context));
            }
        }
        if (failure)
        {
            std::rethrow_exception(failure);
        }
        // Save each result in its registered work condition. Keep the last accepted increment
        // for partially solved steps and expose step.m_gc only when the target was reached.
        this->m_linear_solver_backend = "not_run";
        std::unordered_map<torch::Device, size_t> last;
        for (size_t i = 0; i < count; ++i)
        {
            auto &step = this->m_steps[i];
            const auto &result = results[i];
            if (contexts.size() > 1 && result.m_gc.defined() && result.m_gc.is_cuda())
            {
                // The caller can release its result while operations on its current stream are pending.
                const auto device = result.m_gc.device();
                const c10::impl::VirtualGuardImpl impl(device.type());
                impl.recordDataPtrOnStream(result.m_gc.storage().data_ptr(), impl.getStream(device));
            }
            step.m_result = result;
            if (result.m_gc.defined())
            {
                step.m_result.m_gc = result.m_gc.clone();
            }
            step.m_gc = result.m_converged ? step.m_result.m_gc : torch::Tensor{};
            if (result.m_gc.defined())
            {
                last[result.m_gc.device()] = i;
                this->m_linear_solver_backend = result.m_backend;
            }
        }
        // Restore each device to the last executed step in registration order at its accepted load factor.
        for (auto [device, i] : last)
        {
            const auto parent = this->m_parents[i];
            prepared.at(device)->apply(parent ? &this->m_steps[*parent] : nullptr, this->m_steps[i],
                                       results[i].m_factor);
        }
        // Sensitivity uses the model identity and device revision to verify the saved equilibrium.
        this->m_assembly = &p_assembly;
        this->m_revisions.clear();
        for (const auto &[device, slot] : prepared)
        {
            this->m_revisions.emplace(device, slot->get_revision());
        }
        log_message(LogLevel::info, "------------------------ FEA Finished ------------------------");
        return results;
    }
    torch::Tensor StaticImplicitSolver::get_sensitivity(
        Assembly &p_assembly, const std::string &p_name, const torch::Tensor &p_design,
        const std::function<void(const torch::Tensor &)> &p_apply_design,
        const std::function<torch::Tensor(const AssemblyRuntime &, const torch::Tensor &)> &p_objective)
    {
        const auto i = this->m_indices.at(p_name);
        TORCH_CHECK(this->m_assembly == &p_assembly &&
                        this->m_steps[i].m_result.m_converged,
                    "Solve this model and step before sensitivity.");
        const torch::NoGradGuard numeric_phase;
        const auto &step = this->m_steps[i];
        const auto &result = step.m_result;
        auto &runtime = p_assembly.get_runtime(result.m_gc.device());
        TORCH_CHECK(this->m_revisions.at(runtime.get_device()) == runtime.get_revision(),
                    "Solve this device geometry again before sensitivity.");
        const c10::DeviceGuard device_guard(runtime.get_device());
        runtime.apply(nullptr, step, 1.);
        const auto original = p_design.detach().cpu().clone();
        const auto equilibrium = result.m_gc;
        const auto system = runtime.assemble_gc_system(equilibrium);
        auto factors = SparseSolver::from_coo(system.m_indices, system.m_values, result.m_gc.numel());
        if (result.m_gc.numel())
        {
            factors.factorize();
        }
        /// Restores numeric parameters and the selected equilibrium work condition.
        const auto restore = [&]()
        {
            p_apply_design(original);
            AssemblyRuntime prepared(runtime.m_assembly, runtime.get_device());
            runtime._publish(prepared);
            runtime.apply(nullptr, step, 1.);
            this->m_revisions.at(runtime.get_device()) = runtime.get_revision();
        };
        torch::Tensor gradient;
        try
        {
            const at::AutoGradMode sensitivity_phase(true);
            const auto design = original.clone().requires_grad_(true);
            const auto gc = equilibrium.detach().clone().requires_grad_(true);
            p_apply_design(design);
            AssemblyRuntime prepared(runtime.m_assembly, runtime.get_device());
            runtime._publish(prepared);
            runtime.apply(nullptr, step, 1.);
            const auto objective = p_objective(runtime, gc);
            TORCH_CHECK(objective.numel() == 1, "Expected a scalar objective.");
            TORCH_CHECK(objective.requires_grad(), "Objective function must depend on the displacement GC.");
            objective.backward({}, true);
            TORCH_CHECK(gc.grad().defined(), "Objective function must depend on the displacement GC.");
            if (gc.numel())
            {
                const auto adjoint = factors.solve(-gc.grad().detach());
                adjoint.dot(runtime.assemble_gc_force(gc)).backward();
            }
            gradient = design.grad().defined() ? design.grad().detach().clone() : torch::zeros_like(design);
        }
        catch (...)
        {
            restore();
            throw;
        }
        restore();
        return gradient;
    }
}  // namespace torchfea
