#include "solver/static/solver.h"

#include "logging.h"
#include "solver/sparse_solver.h"

#include <c10/core/DeviceGuard.h>
#include <c10/core/StreamGuard.h>
#include <c10/util/ScopeExit.h>

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <thread>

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
            log_message(LogLevel::debug,
                        c10::str(p_label, "iter:", p_row.m_iteration, std::fixed,
                                 std::setprecision(2), ", alpha:", p_row.m_alpha,
                                 ", total_time:", p_row.m_total_time, std::scientific, std::setprecision(4),
                                 ", energy:", p_row.m_energy, ", delta_energy:", p_row.m_delta_energy,
                                 ", error:", p_row.m_error, std::fixed, std::setprecision(2),
                                 ", Ktime:", p_row.m_assembly_time, ", linear:", p_row.m_linear_time,
                                 ", search:", p_row.m_search_time, ", step:", p_row.m_step_time,
                                 ", backend:", p_row.m_backend));
            // Concurrent progress belongs in the log, without interleaved terminal tables.
            if (!p_label.empty() || !show_iteration_progress())
            {
                return;
            }
            static std::mutex output_mutex;
            const std::lock_guard lock(output_mutex);
            if (p_row.m_iteration > 1)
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
        }
    }  // namespace

    StaticImplicitSolver::StaticImplicitSolver(StaticOptions p_options) : m_options(std::move(p_options))
    {
        if (this->m_options.m_worker_devices.empty())
        {
            this->m_options.m_worker_devices.emplace_back(torch::kCPU);
        }
        TORCH_CHECK(this->m_options.m_maximum_iteration >= 0 && this->m_options.m_tolerance > 0 &&
                        this->m_options.m_maximum_step_length > 0 &&
                        0 < this->m_options.m_minimum_increment &&
                        this->m_options.m_minimum_increment <= this->m_options.m_maximum_increment &&
                        0 < this->m_options.m_initial_increment && this->m_options.m_initial_increment <= 1 &&
                        this->m_options.m_maximum_increment <= 1 && 0 < this->m_options.m_cutback_factor &&
                        this->m_options.m_cutback_factor < 1 && this->m_options.m_growth_factor >= 1 &&
                        this->m_options.m_maximum_cutbacks >= 0,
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

    const WorkCondition &StaticImplicitSolver::get_step(const std::string &p_name) const
    {
        return this->m_steps.at(this->m_indices.at(p_name));
    }

    const StaticResult &StaticImplicitSolver::get_result(const std::string &p_name) const
    {
        const auto index = this->m_indices.at(p_name);
        TORCH_CHECK(index < this->m_results.size(), "Work condition has not been solved: ", p_name);
        return this->m_results[index];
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
        this->m_indices.emplace(p_step.m_name, this->m_steps.size());
        this->m_steps.push_back(std::move(p_step));
        this->m_parents.push_back(parent);
    }

    std::vector<StaticResult> StaticImplicitSolver::solve(Assembly &p_assembly, const torch::Tensor p_gc0)
    {
        std::map<std::string, torch::Tensor> guesses;
        if (p_gc0.defined())
        {
            for (size_t i = 0; i < this->m_steps.size(); ++i)
            {
                if (!this->m_parents[i])
                {
                    guesses.emplace(this->m_steps[i].m_name, p_gc0);
                }
            }
        }
        return this->solve(p_assembly, std::move(guesses));
    }

    std::vector<StaticResult> StaticImplicitSolver::solve(Assembly &p_assembly,
                                                         std::map<std::string, torch::Tensor> p_gc0)
    {
        TORCH_CHECK(!this->m_steps.empty(), "Define a root work condition first.");
        const torch::NoGradGuard numeric_phase;
        p_assembly.build_runtimes(this->m_options.m_worker_devices);
        this->m_assembly.reset();
        this->m_results.clear();
        std::unordered_map<torch::Device, AssemblyRuntime *> prepared;
        std::vector<c10::Stream> streams;
        std::vector<AssemblyRuntime *> contexts;
        std::vector<std::unique_ptr<AssemblyRuntime>> extra_contexts;
        for (const auto requested : this->m_options.m_worker_devices)
        {
            const auto device = resolve_device(requested);
            const auto existing = prepared.find(device);
            if (existing == prepared.end())
            {
                auto &slot = p_assembly.get_runtime(device);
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
        const auto zero = contexts.front()->get_initial_gc();
        std::vector<torch::Tensor> initial(this->m_steps.size(), zero);
        for (const auto &[name, gc] : p_gc0)
        {
            const auto it = this->m_indices.find(name);
            TORCH_CHECK(it != this->m_indices.end(), "Unknown work condition for initial GC: ", name);
            TORCH_CHECK(!this->m_parents[it->second], "Initial GC is only allowed for root work conditions: ", name);
            TORCH_CHECK(gc.defined() && gc.layout() == torch::kStrided && gc.dim() == 1 &&
                            gc.scalar_type() == torch::kDouble && gc.numel() == zero.numel() &&
                            torch::isfinite(gc).all().item<bool>(),
                        "Invalid initial GC for ", name, ": expected a finite float64 vector of length ", zero.numel());
            initial[it->second] = gc;
            if (!gc.is_cpu() && !prepared.contains(gc.device()))
            {
                streams.push_back(c10::impl::VirtualGuardImpl(gc.device().type()).getStream(gc.device()));
            }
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
        // Serve waiting workers in arrival order. A producer rejoining the queue must not
        // reclaim its own child ahead of a worker already waiting for work.
        size_t next_ticket = 0;
        size_t serving = 0;
        std::mutex mutex;
        std::condition_variable changed;
        std::exception_ptr failure;
        struct WorkerStats
        {
            size_t m_tasks = 0;     ///< Steps solved or attempted by this worker, excluding skips.
            double m_busy = 0.;     ///< Wall seconds from claiming a step through device synchronization.
        };
        std::vector<WorkerStats> stats(contexts.size());
        const bool parallel = contexts.size() > 1;
        /// Runs ready work on one bound device and releases children after their parent finishes.
        /// @param[in] p_worker Zero-based slot in the configured worker list.
        const auto run = [&](const size_t p_worker)
        {
            auto &context = *contexts[p_worker];
            auto &worker = stats[p_worker];
            std::string label;
            std::optional<c10::Stream> worker_stream;
            try
            {
                const torch::NoGradGuard worker_phase;
                const c10::DeviceGuard device_guard(context.get_device());
                const c10::MultiStreamGuard caller_streams(streams);
                if (parallel && context.get_device().is_cuda())
                {
                    const c10::impl::VirtualGuardImpl impl(context.get_device().type());
                    worker_stream = impl.getStreamFromGlobalPool(context.get_device());
                }
                const c10::OptionalStreamGuard stream_guard(worker_stream);
                while (true)
                {
                    size_t i;
                    {
                        // Claim one ready step under the queue lock, then release the lock for the solve.
                        std::unique_lock lock(mutex);
                        const auto ticket = next_ticket++;
                        changed.wait(lock,
                                     [&]
                                     {
                                         return failure || !remaining || (ticket == serving && !ready.empty());
                                     });
                        if (failure || !remaining)
                        {
                            return;
                        }
                        i = *ready.begin();
                        ready.erase(ready.begin());
                        ++serving;
                        if (!ready.empty())
                        {
                            changed.notify_all();
                        }
                    }
                    // Only roots accept initial guesses. Children continue from the parent equilibrium.
                    // For each increment, _solve_with_cutback applies the interpolated work condition to all
                    // loads in this worker context before running Newton iterations.
                    const auto parent = this->m_parents[i];
                    if (parallel)
                    {
                        label = c10::str("[task=", this->m_steps[i].m_name, " worker=", p_worker + 1,
                                         " device=", context.get_device(), "] ");
                    }
                    if (!parent || results[*parent].m_converged)
                    {
                        const auto start = seconds();
                        const auto &gc = parent ? results[*parent].m_gc : initial[i];
                        results[i] = this->_solve_with_cutback(context, i, gc, label);
                        if (worker_stream)
                        {
                            // Publish completed displacements before a child runs on another stream.
                            worker_stream->synchronize();
                        }
                        if (parallel)
                        {
                            const auto elapsed = seconds() - start;
                            ++worker.m_tasks;
                            worker.m_busy += elapsed;
                            log_message(LogLevel::info, c10::str(label, "finished converged=",
                                results[i].m_converged ? "yes" : "no", " elapsed_s=", std::fixed,
                                std::setprecision(6), elapsed));
                        }
                    }
                    else
                    {
                        log_message(LogLevel::warning,
                                    c10::str(label, "Work condition ", this->m_steps[i].m_name,
                                             " skipped because parent ", this->m_steps[*parent].m_name,
                                             " did not converge"));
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
                if (!label.empty())
                {
                    log_message(LogLevel::error, label + "aborted");
                }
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
        const auto pool_start = seconds();
        if (!parallel)
        {
            run(0);
        }
        else
        {
            // The queue handles cancellation. Join even if starting a later worker throws.
            std::vector<std::thread> workers;
            workers.reserve(contexts.size());
            const auto join_workers = c10::make_scope_exit([&workers]
            {
                for (auto &worker : workers)
                {
                    worker.join();
                }
            });
            for (size_t i = 0; i < contexts.size(); ++i)
            {
                workers.emplace_back(run, i);
            }
        }
        if (failure)
        {
            std::rethrow_exception(failure);
        }
        if (parallel)
        {
            const auto elapsed = seconds() - pool_start;
            for (size_t i = 0; i < contexts.size(); ++i)
            {
                log_message(LogLevel::info,
                            c10::str("[worker=", i + 1, " device=", contexts[i]->get_device(),
                                     "] tasks=", stats[i].m_tasks, " busy_s=", std::fixed,
                                     std::setprecision(6), stats[i].m_busy, " pool_s=", elapsed));
            }
        }
        // Keep the equilibrium used for derivatives independent of the caller's writable tensors.
        auto snapshots = results;
        this->m_linear_solver_backend = "not_run";
        std::unordered_map<torch::Device, size_t> last;
        for (size_t i = 0; i < count; ++i)
        {
            const auto &step = this->m_steps[i];
            auto &result = results[i];
            auto &snapshot = snapshots[i];
            // Even skipped steps retain their target inputs.
            result.m_work_condition.m_name = step.m_name;
            snapshot.m_work_condition.m_name = step.m_name;
            for (const auto &[name, parameters] : step.m_load_parameters)
            {
                TORCH_CHECK(parameters, "Missing load parameters for ", name);
                result.m_work_condition.m_load_parameters.emplace(name, parameters->detached_copy());
                snapshot.m_work_condition.m_load_parameters.emplace(name, parameters->detached_copy());
            }
            if (result.m_gc.defined())
            {
                snapshot.m_gc = result.m_gc.clone();
                last[result.m_execution_device] = i;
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
        this->m_results = std::move(snapshots);
        // Sensitivity uses the model identity and device revision to verify the saved equilibrium.
        this->m_assembly = p_assembly.weak_from_this();
        this->m_revisions.clear();
        for (const auto &[device, slot] : prepared)
        {
            this->m_revisions.emplace(device, slot->get_revision());
        }
        log_message(LogLevel::info, "------------------------ FEA Finished ------------------------");
        return results;
    }

    StaticResult StaticImplicitSolver::_solve_with_cutback(AssemblyRuntime &p_runtime, const size_t p_index,
                                                           const torch::Tensor &p_GC,
                                                           const std::string &p_label) const
    {
        const auto t00 = seconds();
        const auto &step = this->m_steps[p_index];
        const auto parent = this->m_parents[p_index] ? &this->m_steps.at(*this->m_parents[p_index]) : nullptr;
        if (!p_label.empty())
        {
            log_message(LogLevel::info, c10::str(p_label, "started parent=", parent ? parent->m_name : "root"));
        }
        else if (this->m_steps.size() > 1)
        {
            log_message(LogLevel::info, c10::str("work_condition:", step.m_name,
                                                 ", parent:", parent ? parent->m_name : "root"));
        }
        StaticResult result;
        IterationState state;
        state.m_label = p_label;
        auto GC_accepted = p_GC.detach().to(p_runtime.get_device(), p_GC.scalar_type(), false, true);
        double accepted_factor = 0.;
        auto increment = std::min(this->m_options.m_initial_increment, this->m_options.m_maximum_increment);
        int cutback_count = 0;

        // Start at the parent load (zero for the root). By default the first trial applies the full target.
        p_runtime.apply(parent, step, accepted_factor);
        while (accepted_factor < 1. - 1e-14)
        {
            const auto trial_increment = std::min(increment, 1. - accepted_factor);
            const auto trial_factor = accepted_factor + trial_increment;
            p_runtime.apply(parent, step, trial_factor);

            auto GC_trial = GC_accepted;
            bool failure = true;
            try
            {
                failure = !this->_solve_iteration(p_runtime, GC_trial, state);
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
                            c10::str(p_label, "load increment ", trial_factor, " failed: ", error.what()));
            }
            if (!failure)
            {
                GC_accepted = GC_trial.detach().clone();
                accepted_factor = trial_factor;
                increment = std::min(this->m_options.m_maximum_increment,
                                     trial_increment * this->m_options.m_growth_factor);
                continue;
            }

            // Discard the failed trial and restore the last accepted load before deciding to retry.
            p_runtime.apply(parent, step, accepted_factor);
            ++cutback_count;
            if (cutback_count >= this->m_options.m_maximum_cutbacks ||
                trial_increment <= this->m_options.m_minimum_increment * (1. + 1e-12))
            {
                log_message(LogLevel::warning,
                            c10::str(p_label, "Static solve stopped at load factor ", accepted_factor, " after ",
                                     cutback_count, " cutbacks"));
                break;
            }
            increment = std::max(this->m_options.m_minimum_increment,
                                 trial_increment * this->m_options.m_cutback_factor);
        }

        p_runtime.apply(parent, step, accepted_factor);
        result.m_factor = accepted_factor;
        result.m_converged = accepted_factor >= 1. - 1e-14;
        log_message(LogLevel::info, c10::str(p_label, "total_iter:", state.m_iter_now, ", total_time:", std::fixed,
                                             std::setprecision(2), seconds() - t00));
        double error = 0.;
        if (GC_accepted.numel())
        {
            error = p_runtime.assemble_gc_system(GC_accepted).m_force.abs().max().item<double>();
        }
        log_message(LogLevel::info, c10::str(p_label, "max_error:", std::scientific, std::setprecision(4), error));
        result.m_backend = state.m_backend;
        result.m_gc = GC_accepted.cpu();
        result.m_execution_device = p_runtime.get_device();
        return result;
    }

    std::tuple<double, torch::Tensor, torch::Tensor>
    StaticImplicitSolver::_line_search(const AssemblyRuntime &p_runtime, const torch::Tensor &p_GC0,
                                       torch::Tensor p_dGC, const torch::Tensor &p_R,
                                       const torch::Tensor &p_energy0, const std::string &p_label) const
    {
        // Line search. Reverse an uphill Newton direction before backtracking.
        double alpha = 1.;
        constexpr double c1 = .3;
        auto deltaE = (p_dGC * p_R).sum();
        if (deltaE.item<double>() > 0)
        {
            p_dGC = -p_dGC;
            deltaE = -deltaE;
            log_message(LogLevel::warning, p_label + "Newton direction is not a descent direction");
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
                (alpha * p_dGC).abs().max().item<double>() > this->m_options.m_maximum_step_length)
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

    bool StaticImplicitSolver::_solve_iteration(const AssemblyRuntime &p_runtime, torch::Tensor &p_GC,
                                                IterationState &p_state) const
    {
        // Initialize the iteration count, time and energy for this load trial.
        p_state.m_iter_now = 0;
        const auto t00 = seconds();
        if (p_GC.numel() == 0)
        {
            return true;
        }
        const auto tol_error = this->m_options.m_tolerance;
        auto energy = p_runtime.total_potential_energy(p_GC);
        auto dGC = torch::zeros_like(p_GC);

        // The cutback score and the consecutive small-step count for CG are independent.
        int64_t low_alpha = 0;
        double alpha = 0.;
        p_state.m_low_alpha_count = 0;

        while (true)
        {
            if (p_state.m_iter_now > this->m_options.m_maximum_iteration)
            {
                log_message(LogLevel::warning, p_state.m_label + "Maximum Newton iteration count reached");
                return false;
            }

            // Calculate the force vector and tangential stiffness matrix.
            const auto t1 = seconds();
            const auto [R, K_indices, K_values] = p_runtime.assemble_gc_system(p_GC);
            ++p_state.m_iter_now;

            // Evaluate the Newton direction.
            const auto t2 = seconds();
            dGC = this->_solve_linear_equation(p_state, K_indices, K_values, -R, alpha, dGC).flatten();

            // Line search.
            const auto t3 = seconds();
            torch::Tensor GCnew, energynew;
            std::tie(alpha, GCnew, energynew) = this->_line_search(p_runtime, p_GC, dGC, R, energy, p_state.m_label);
            const auto error = R.abs().max().item<double>();
            if (alpha == 0.)
            {
                return error <= tol_error;
            }

            // If convergence is difficult, ask the outer loop to reduce the load increment.
            if (alpha < 0.1)
            {
                ++low_alpha;
            }
            else
            {
                low_alpha = std::max<int64_t>(low_alpha - 5, 0);
            }
            if (low_alpha > 10)
            {
                return false;
            }

            // Update the generalized coordinates and energy.
            p_GC = GCnew;
            energynew = p_runtime.total_potential_energy(p_GC);
            const auto t4 = seconds();
            log_iteration(p_state.m_label, {p_state.m_iter_now, alpha, t4 - t00, energynew.item<double>(),
                                            energynew.item<double>() - energy.item<double>(), error,
                                            t2 - t1, t3 - t2, t4 - t3, t4 - t1, p_state.m_backend});
            energy = energynew;
            if (dGC.abs().max().item<double>() < tol_error && error < tol_error)
            {
                break;
            }
        }
        return true;
    }

    torch::Tensor
    StaticImplicitSolver::_solve_linear_equation(IterationState &p_state, const torch::Tensor &p_K_indices,
                                                 const torch::Tensor &p_K_values, const torch::Tensor &p_R,
                                                 const double p_alpha0, const torch::Tensor &p_dGC0) const
    {
        const auto matrix_size = p_K_indices.numel() ? p_K_indices.max().item<int64_t>() + 1 : 0;
        if (matrix_size != p_R.numel())
        {
            throw std::invalid_argument(c10::str(
                "Reduced stiffness matrix and residual have different dimensions: matrix=", matrix_size,
                ", residual=", p_R.numel(), ". Check active constraints and boundary conditions."));
        }

        // Precondition the linear equation and scale the previous Newton direction for CG.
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

        // Count consecutive small multipliers. The first Newton solve starts with alpha0 = 0.
        if (p_alpha0 < 1e-1)
        {
            ++p_state.m_low_alpha_count;
        }
        else
        {
            p_state.m_low_alpha_count = 0;
        }

        // Use a direct solve after five small steps, near equilibrium, or on the CPU.
        torch::Tensor dx;
        if (p_state.m_low_alpha_count > 5 || R_preconditioned.abs().max().item<double>() < 1e-2 ||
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
}  // namespace torchfea
