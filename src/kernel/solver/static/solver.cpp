#include "solver/static/solver.h"

#include "logging.h"
#include "serialization/archive.h"
#include "solver/sparse_solver.h"

#include <c10/core/DeviceGuard.h>
#include <c10/core/StreamGuard.h>

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <utility>
#include <unordered_set>

namespace torchfea
{
    namespace
    {
        /// Numeric fields of the original Newton progress row, measured in seconds and model energy units.
        struct IterationLogRow
        {
            int64_t m_iteration;    ///< Current Newton assembly iteration, starting at one.
            double m_alpha;         ///< Accepted backtracking multiplier.
            double m_total_time;    ///< Elapsed wall time of the current increment trial, in seconds.
            double m_energy;        ///< Potential energy after the accepted update.
            double m_delta_energy;  ///< Change in potential energy during this update.
            double m_error;         ///< Maximum residual magnitude before this update.
            double m_assembly_time; ///< Residual and tangent assembly time, in seconds.
            double m_linear_time;   ///< Linear factorization and solve time, in seconds.
            double m_search_time;   ///< Descent checks and backtracking time, in seconds.
            double m_step_time;     ///< Complete Newton update time, in seconds.
            std::string m_backend;  ///< Actual sparse linear solver backend.
        };

        /// Formats a solver message with the same stream manipulators as the iteration table.
        ///
        /// @param[in] p_values Text, numeric fields and formatting instructions in output order.
        /// @return Complete log or diagnostic message.
        template <class... Args> std::string message(const Args &...p_values)
        {
            std::ostringstream output;
            (output << ... << p_values);
            return output.str();
        }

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
            log_message(LogLevel::debug, message(p_label, "iter:", p_row.m_iteration, std::fixed, std::setprecision(2),
                                                 ", alpha:", p_row.m_alpha, ", total_time:", p_row.m_total_time,
                                                 std::scientific, std::setprecision(4), ", energy:", p_row.m_energy,
                                                 ", delta_energy:", p_row.m_delta_energy, ", error:", p_row.m_error,
                                                 std::fixed, std::setprecision(2), ", Ktime:", p_row.m_assembly_time,
                                                 ", linear:", p_row.m_linear_time, ", search:", p_row.m_search_time,
                                                 ", step:", p_row.m_step_time, ", backend:", p_row.m_backend));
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
                << p_row.m_alpha << std::setw(8) << p_row.m_total_time << std::scientific << std::setprecision(4)
                << std::setw(15) << p_row.m_energy << std::setw(15) << p_row.m_delta_energy << std::setw(15)
                << p_row.m_error << std::fixed << std::setprecision(2) << std::setw(10) << p_row.m_assembly_time
                << std::setw(10) << p_row.m_linear_time << std::setw(10) << p_row.m_search_time << std::setw(10)
                << p_row.m_step_time << std::setw(10) << p_row.m_backend;
            std::cout << "    iter   alpha   total         energy   delta_energy          error"
                         "     Ktime    linear    search      step   backend\n"
                      << row.str() << '\n'
                      << std::flush;
        }
    } // namespace

    void StaticOptions::validate() const
    {
        TORCH_CHECK(this->m_maximum_iteration >= 0 && this->m_tolerance > 0 && this->m_maximum_step_length > 0 &&
                        0 < this->m_minimum_increment && this->m_minimum_increment <= this->m_maximum_increment &&
                        0 < this->m_initial_increment && this->m_initial_increment <= 1 &&
                        this->m_maximum_increment <= 1 && 0 < this->m_cutback_factor && this->m_cutback_factor < 1 &&
                        this->m_growth_factor >= 1 && this->m_maximum_cutbacks >= 0,
                    "Invalid static options.");
    }

    void StaticOptions::serialize(archive::Writer &p_out) const
    {
        p_out.integer(this->m_maximum_iteration);
        p_out.real(this->m_tolerance);
        p_out.real(this->m_initial_increment);
        p_out.real(this->m_maximum_increment);
        p_out.real(this->m_minimum_increment);
        p_out.real(this->m_cutback_factor);
        p_out.real(this->m_growth_factor);
        p_out.integer(this->m_maximum_cutbacks);
        p_out.real(this->m_maximum_step_length);
        p_out.integer(this->m_worker_devices.size());
        for (const auto device : this->m_worker_devices)
        {
            p_out.text(device.str());
        }
    }

    StaticOptions StaticOptions::deserialize(archive::Reader &p_in)
    {
        /// @return Nonnegative iteration or cutback limit stored as an archive integer.
        const auto read_limit = [&]
        {
            const auto value = p_in.integer();
            TORCH_CHECK(value >= 0 && value <= std::numeric_limits<int>::max(), "Invalid static solver limit.");
            return static_cast<int>(value);
        };
        StaticOptions options;
        options.m_maximum_iteration = read_limit();
        options.m_tolerance = p_in.real();
        options.m_initial_increment = p_in.real();
        options.m_maximum_increment = p_in.real();
        options.m_minimum_increment = p_in.real();
        options.m_cutback_factor = p_in.real();
        options.m_growth_factor = p_in.real();
        options.m_maximum_cutbacks = read_limit();
        options.m_maximum_step_length = p_in.real();
        for (auto n = p_in.count(); n; --n)
        {
            options.m_worker_devices.emplace_back(p_in.text());
        }
        return options;
    }

    StaticImplicitSolver::StaticImplicitSolver(StaticOptions p_options) : m_options(std::move(p_options))
    {
        if (this->m_options.m_worker_devices.empty())
        {
            this->m_options.m_worker_devices.emplace_back(torch::kCPU);
        }
        this->m_options.validate();
    }

    void StaticImplicitSolver::serialize(archive::Writer &p_out) const
    {
        this->m_options.serialize(p_out);
        p_out.integer(this->m_steps.size());
        for (const auto &[condition, parent] : this->m_steps)
        {
            condition.serialize(p_out);
            p_out.text(parent ? this->get_step_name(*parent) : std::string_view{});
        }
    }

    std::unique_ptr<StaticImplicitSolver> StaticImplicitSolver::deserialize(archive::Reader &p_in,
                                                                            std::vector<torch::Device> p_devices)
    {
        auto options = StaticOptions::deserialize(p_in);
        if (!p_devices.empty())
        {
            options.m_worker_devices = std::move(p_devices);
        }

        auto solver = std::make_unique<StaticImplicitSolver>(std::move(options));
        for (auto count = p_in.count(); count; --count)
        {
            auto step = WorkCondition::deserialize(p_in);
            if (step.m_name.empty())
            {
                return {};
            }
            const auto parent = p_in.text();
            solver->add_step(std::move(step), parent.empty() ? std::nullopt : std::optional(parent));
        }
        return solver;
    }

    std::string StaticImplicitSolver::get_linear_solver_backend() const
    {
        for (auto it = this->m_results.rbegin(); it != this->m_results.rend(); ++it)
        {
            if (it->m_gc.defined())
            {
                return it->m_backend;
            }
        }
        return "not_run";
    }

    std::vector<std::string> StaticImplicitSolver::get_step_names() const
    {
        std::vector<std::string> names;
        names.reserve(this->m_steps.size());
        for (const auto &step : this->m_steps)
        {
            names.push_back(step.m_condition.m_name);
        }
        return names;
    }

    std::optional<std::string> StaticImplicitSolver::get_parent(const std::string &p_name) const
    {
        const auto parent = this->m_steps.at(this->m_indices.at(p_name)).m_parent;
        return parent ? std::optional<std::string>(this->get_step_name(*parent)) : std::nullopt;
    }

    const StaticResult &StaticImplicitSolver::get_result(const std::string &p_name) const
    {
        const auto step = this->m_indices.find(p_name);
        TORCH_CHECK(step != this->m_indices.end(), "Unknown work condition: ", p_name);
        TORCH_CHECK(step->second < this->m_results.size(), "Work condition has not been solved: ", p_name);
        return this->m_results[step->second];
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
        this->m_steps.push_back({std::move(p_step), parent});
    }

    std::vector<StaticResult> StaticImplicitSolver::solve(
        const std::unordered_map<torch::Device, std::shared_ptr<Assembly>> &p_models, const InitialGC &p_gc0)
    {
        // All workers use the same model. Capture its identity before applying the first load.
        const auto model_hash = p_models.at(torch::kCPU)->get_model_hash();

        // Worker order and multiplicity come from the configuration, including repeated devices.
        std::vector<std::shared_ptr<Assembly>> worker_models;
        worker_models.reserve(this->m_options.m_worker_devices.size());
        std::unordered_set<torch::Device> devices;
        for (const auto requested : this->m_options.m_worker_devices)
        {
            const auto device = resolve_device(requested);
            const auto &local_assembly = p_models.at(device);
            if (devices.insert(device).second)
            {
                worker_models.push_back(local_assembly);
            }
            else
            {
                // Additional workers share device state and own their loads and RGC buffers.
                worker_models.push_back(local_assembly->shallow_copy(device));
            }
        }

        // The single worker runs on the caller's streams. Threads also need streams for initial guesses.
        const bool parallel = worker_models.size() > 1;
        std::vector<c10::Stream> streams;
        if (parallel)
        {
            for (const auto &[name, gc] : p_gc0)
            {
                devices.insert(gc.device());
            }
            for (const auto device : devices)
            {
                if (!device.is_cpu())
                {
                    const auto stream = c10::impl::VirtualGuardImpl(device.type()).getStream(device);
                    stream.synchronize();
                    streams.push_back(stream);
                }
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
            if (const auto parent = this->m_steps[i].m_parent)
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

        /// Stops dispatch and wakes waiting workers while preserving the first exception.
        /// @param[in] p_error Exception from thread startup or task execution.
        const auto cancel = [&](const std::exception_ptr &p_error)
        {
            {
                const std::lock_guard lock(mutex);
                if (!failure)
                {
                    failure = p_error;
                }
            }
            changed.notify_all();
        };

        struct WorkerStats
        {
            size_t m_tasks = 0; ///< Steps solved or attempted by this worker, excluding skips.
            double m_busy = 0.; ///< Wall seconds from claiming a step through device synchronization.
        };
        std::vector<WorkerStats> stats(worker_models.size());

        /// Runs ready work on one bound device and releases children after their parent finishes.
        /// @param[in] p_worker Zero-based slot in the configured worker list.
        const auto run = [&](const size_t p_worker)
        {
            auto &context = *worker_models[p_worker];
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
                                     [&] { return failure || !remaining || (ticket == serving && !ready.empty()); });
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
                    const auto &[step, parent] = this->m_steps[i];
                    if (parallel)
                    {
                        label = message("[task=", step.m_name, " worker=", p_worker + 1,
                                        " device=", context.get_device(), "] ");
                    }
                    if (!parent || results[*parent].m_converged)
                    {
                        const auto start = seconds();
                        torch::Tensor gc;
                        if (parent)
                        {
                            gc = results[*parent].m_gc;
                        }
                        else if (const auto it = p_gc0.find(step.m_name); it != p_gc0.end())
                        {
                            gc = it->second;
                        }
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
                            log_message(LogLevel::info,
                                        message(label, "finished converged=", results[i].m_converged ? "yes" : "no",
                                                " elapsed_s=", std::fixed, std::setprecision(6), elapsed));
                        }
                    }
                    else
                    {
                        log_message(LogLevel::warning,
                                    message(label, "Work condition ", step.m_name, " skipped because parent ",
                                            this->get_step_name(*parent), " did not converge"));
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
                cancel(std::current_exception());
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
            std::vector<std::thread> workers;
            workers.reserve(worker_models.size());
            try
            {
                for (size_t i = 0; i < worker_models.size(); ++i)
                {
                    workers.emplace_back(run, i);
                }
            }
            catch (...)
            {
                // Cancel the queue if a later thread fails to start. Join all started workers before rethrowing.
                cancel(std::current_exception());
            }
            for (auto &worker : workers)
            {
                worker.join();
            }
        }
        if (failure)
        {
            std::rethrow_exception(failure);
        }
        if (parallel)
        {
            const auto elapsed = seconds() - pool_start;
            for (size_t i = 0; i < worker_models.size(); ++i)
            {
                log_message(LogLevel::info, message("[worker=", i + 1, " device=", worker_models[i]->get_device(),
                                                    "] tasks=", stats[i].m_tasks, " busy_s=", std::fixed,
                                                    std::setprecision(6), stats[i].m_busy, " pool_s=", elapsed));
            }
        }
        // Keep the solver's snapshots independent of the caller's writable tensors.
        auto snapshots = results;
        for (size_t i = 0; i < count; ++i)
        {
            const auto &step = this->m_steps[i].m_condition;
            auto &result = results[i];
            auto &snapshot = snapshots[i];
            // Even skipped steps retain their model and target inputs.
            result.m_model_hash = snapshot.m_model_hash = model_hash;
            result.m_work_condition = step.detached_copy();
            snapshot.m_work_condition = step.detached_copy();
            if (!result.m_converged && result.m_gc.defined())
            {
                snapshot.m_accepted_condition = result.m_accepted_condition.detached_copy();
            }
            if (result.m_gc.defined())
            {
                snapshot.m_gc = result.m_gc.clone();
            }
        }
        this->m_results = std::move(snapshots);
        log_message(LogLevel::info, "------------------------ FEA Finished ------------------------");
        return results;
    }

    StaticResult StaticImplicitSolver::_solve_with_cutback(Assembly &p_assembly, const size_t p_index,
                                                           const torch::Tensor &p_GC, const std::string &p_label) const
    {
        const auto t00 = seconds();
        const auto &[step, parent_index] = this->m_steps[p_index];
        const auto parent = parent_index ? &this->m_steps[*parent_index].m_condition : nullptr;
        if (!p_label.empty())
        {
            log_message(LogLevel::info, message(p_label, "started parent=", parent ? parent->m_name : "root"));
        }
        else if (this->m_steps.size() > 1)
        {
            log_message(LogLevel::info,
                        message("work_condition:", step.m_name, ", parent:", parent ? parent->m_name : "root"));
        }
        StaticResult result;
        IterationState state;
        state.m_label = p_label;
        auto GC_accepted = p_GC.defined() ? p_GC.detach().to(p_assembly.get_device(), p_GC.scalar_type(), false, true)
                                          : p_assembly.get_initial_gc();
        double accepted_factor = 0.;
        auto increment = std::min(this->m_options.m_initial_increment, this->m_options.m_maximum_increment);
        int cutback_count = 0;

        // Each trial interpolates from the parent directly, including the first trial at a root.
        int64_t total_iterations = 0;
        while (accepted_factor < 1. - 1e-14)
        {
            const auto trial_increment = std::min(increment, 1. - accepted_factor);
            const auto trial_factor = accepted_factor + trial_increment;
            p_assembly.apply(parent, step, trial_factor);

            auto GC_trial = GC_accepted;
            bool failure = true;
            try
            {
                failure = !this->_solve_iteration(p_assembly, GC_trial, state);
            }
            catch (const std::exception &error)
            {
                if (!dynamic_cast<const c10::Error *>(&error) && !dynamic_cast<const std::runtime_error *>(&error) &&
                    !dynamic_cast<const std::invalid_argument *>(&error))
                {
                    throw;
                }
                log_message(LogLevel::warning,
                            message(p_label, "load increment ", trial_factor, " failed: ", error.what()));
            }
            total_iterations += state.m_iter_now;
            if (!failure)
            {
                // Newton replaces the trial vector out of place, so acceptance can transfer its storage.
                GC_accepted = std::move(GC_trial);
                accepted_factor = trial_factor;
                increment =
                    std::min(this->m_options.m_maximum_increment, trial_increment * this->m_options.m_growth_factor);
                continue;
            }

            ++cutback_count;
            if (cutback_count >= this->m_options.m_maximum_cutbacks ||
                trial_increment <= this->m_options.m_minimum_increment * (1. + 1e-12))
            {
                // Only a stopped step needs the previous load for the final residual.
                p_assembly.apply(parent, step, accepted_factor);
                result.m_accepted_condition = p_assembly.get_work_condition();
                log_message(LogLevel::warning, message(p_label, "Static solve stopped at load factor ", accepted_factor,
                                                       " after ", cutback_count, " cutbacks"));
                break;
            }
            increment =
                std::max(this->m_options.m_minimum_increment, trial_increment * this->m_options.m_cutback_factor);
        }

        result.m_factor = accepted_factor;
        result.m_converged = accepted_factor >= 1. - 1e-14;
        log_message(LogLevel::info, message(p_label, "total_iter:", total_iterations, ", total_time:", std::fixed,
                                            std::setprecision(2), seconds() - t00));
        double error = 0.;
        if (GC_accepted.numel())
        {
            error = p_assembly.assemble_gc_force(GC_accepted).abs().max().item<double>();
        }
        log_message(LogLevel::info, message(p_label, "max_error:", std::scientific, std::setprecision(4), error));
        result.m_backend = state.m_backend;
        result.m_gc = GC_accepted.cpu();
        result.m_execution_device = p_assembly.get_device();
        return result;
    }

    std::tuple<double, torch::Tensor, torch::Tensor> StaticImplicitSolver::_line_search(
        const Assembly &p_assembly, const torch::Tensor &p_GC0, torch::Tensor p_dGC, const torch::Tensor &p_R,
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
        if (!torch::isfinite(p_dGC).all().item<bool>())
        {
            throw std::invalid_argument("dGC has nan or inf");
        }
        while (alpha >= 1e-12)
        {
            const auto GCnew = p_GC0 + alpha * p_dGC;
            const auto energy_new = p_assembly.total_potential_energy(GCnew);
            if (!energy_new.isfinite().item<bool>() || (energy_new > p_energy0 + c1 * deltaE * alpha).item<bool>() ||
                (alpha * p_dGC).abs().max().item<double>() > this->m_options.m_maximum_step_length)
            {
                alpha *= .5;
                continue;
            }
            return {alpha, GCnew.detach(), energy_new.detach()};
        }
        return {0., p_GC0, p_energy0};
    }

    bool StaticImplicitSolver::_solve_iteration(const Assembly &p_assembly, torch::Tensor &p_GC,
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
        auto energy = p_assembly.total_potential_energy(p_GC);
        torch::Tensor dGC;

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
            const auto [R, K_indices, K_values] = p_assembly.assemble_gc_system(p_GC);
            ++p_state.m_iter_now;

            // Evaluate the Newton direction.
            const auto t2 = seconds();
            dGC = this->_solve_linear_equation(p_state, K_indices, K_values, -R, alpha, dGC).flatten();

            // Line search.
            const auto t3 = seconds();
            torch::Tensor GCnew, energynew;
            std::tie(alpha, GCnew, energynew) = this->_line_search(p_assembly, p_GC, dGC, R, energy, p_state.m_label);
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

            // The accepted trial already supplies the energy for the next iteration.
            p_GC = GCnew;
            const auto t4 = seconds();
            const auto accepted_energy = energynew.item<double>();
            log_iteration(p_state.m_label, {p_state.m_iter_now, alpha, t4 - t00, accepted_energy,
                                            accepted_energy - energy.item<double>(), error, t2 - t1, t3 - t2, t4 - t3,
                                            t4 - t1, p_state.m_backend});
            energy = energynew;
            if (dGC.abs().max().item<double>() < tol_error && error < tol_error)
            {
                break;
            }
        }
        return true;
    }

    torch::Tensor StaticImplicitSolver::_solve_linear_equation(IterationState &p_state,
                                                               const torch::Tensor &p_K_indices,
                                                               const torch::Tensor &p_K_values,
                                                               const torch::Tensor &p_R, const double p_alpha0,
                                                               const torch::Tensor &p_dGC0) const
    {
        const auto matrix_size = p_K_indices.numel() ? p_K_indices.max().item<int64_t>() + 1 : 0;
        if (matrix_size != p_R.numel())
        {
            throw std::invalid_argument(
                message("Reduced stiffness matrix and residual have different dimensions: matrix=", matrix_size,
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

        // Count consecutive small multipliers. The first Newton solve starts with alpha0 = 0.
        if (p_alpha0 < 1e-1)
        {
            ++p_state.m_low_alpha_count;
        }
        else
        {
            p_state.m_low_alpha_count = 0;
        }

        // CPU uses a direct solver. Other devices also switch to it near equilibrium or after small steps.
        const bool direct = K_values_preconditioned.is_cpu() || p_state.m_low_alpha_count > 5 ||
                            R_preconditioned.abs().max().item<double>() < 1e-2;
        auto solver = SparseSolver::from_coo(p_K_indices, K_values_preconditioned, p_R.numel(), direct ? "auto" : "cg");
        torch::Tensor dx;
        if (direct)
        {
            dx = solver.solve(R_preconditioned);
            p_state.m_low_alpha_count = 0;
        }
        else
        {
            const auto [tol, max_iter] = p_state.m_low_alpha_count > 0 ? std::pair{1e-5, 3000} : std::pair{1e-3, 1200};
            const auto x0 = p_dGC0.defined() ? p_dGC0 * diag : torch::Tensor{};
            dx = solver.solve(R_preconditioned, x0, tol, max_iter);
        }
        p_state.m_backend = solver.get_backend();
        return dx.to(p_R.scalar_type()) / diag;
    }
} // namespace torchfea
