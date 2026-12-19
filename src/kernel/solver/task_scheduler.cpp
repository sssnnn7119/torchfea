#include "solver/task_scheduler.h"

#include "logging.h"

#include <c10/core/DeviceGuard.h>
#include <c10/core/StreamGuard.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <unordered_set>

namespace torchfea
{
    TaskScheduler::TaskScheduler(const std::vector<torch::Device> &p_devices,
                                 const std::unordered_map<torch::Device, std::shared_ptr<Assembly>> &p_models)
    {
        // Worker order and multiplicity come from the configuration, including repeated devices.
        this->m_workers.reserve(p_devices.size());
        std::unordered_set<torch::Device> devices;
        for (const auto requested : p_devices)
        {
            const auto device = resolve_device(requested);
            const auto &local_assembly = p_models.at(device);
            if (devices.insert(device).second)
            {
                this->m_workers.push_back(local_assembly);
            }
            else
            {
                // Additional workers share device state and own their loads and RGC buffers.
                this->m_workers.push_back(local_assembly->shallow_copy(device));
            }
        }
    }

    void TaskScheduler::run(const std::vector<Step> &p_steps,
                            const std::function<bool(Assembly &, size_t, const std::string &)> &p_execute) const
    {
        // A single worker already runs on the caller's streams.
        const bool parallel = this->m_workers.size() > 1;
        std::vector<c10::Stream> streams;
        if (parallel)
        {
            std::unordered_set<torch::Device> devices;
            for (const auto &worker : this->m_workers)
            {
                devices.insert(worker->get_device());
            }
            for (const auto device : devices)
            {
                if (device.is_cuda())
                {
                    // Load CUDA linalg on the caller stream before workers can race on first use (PyTorch #90613).
                    static std::once_flag cuda_linalg;
                    std::call_once(cuda_linalg, [device]
                                   { (void)torch::det(torch::eye(3, torch::device(device).dtype(torch::kDouble))); });
                }
                if (!device.is_cpu())
                {
                    const auto stream = c10::impl::VirtualGuardImpl(device.type()).getStream(device);
                    stream.synchronize();
                    streams.push_back(stream);
                }
            }
        }
        // Build the task tree from parent indices. Only roots are ready initially.
        // Distinct bytes let workers publish independent completion flags before queueing their children.
        // Each step has a fixed result slot, regardless of which worker finishes first.
        const auto count = p_steps.size();
        std::vector<uint8_t> converged(count);
        std::vector<std::vector<size_t>> children(count);
        std::set<size_t> ready;
        for (size_t i = 0; i < count; ++i)
        {
            if (const auto parent = p_steps[i].m_parent)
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
        std::vector<WorkerStats> stats(this->m_workers.size());

        /// Runs ready work on one bound device and releases children after their parent finishes.
        /// @param[in] p_worker Zero-based slot in the configured worker list.
        const auto run = [&](const size_t p_worker)
        {
            auto &context = *this->m_workers[p_worker];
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
                    const auto &[step, parent] = p_steps[i];
                    if (parallel)
                    {
                        std::ostringstream prefix;
                        prefix << "[task=" << step.m_name << " worker=" << p_worker + 1
                               << " device=" << context.get_device() << "] ";
                        label = prefix.str();
                    }
                    if (!parent || converged[*parent])
                    {
                        const auto start = std::chrono::steady_clock::now();
                        converged[i] = p_execute(context, i, label);
                        if (worker_stream)
                        {
                            // Publish completed displacements before a child runs on another stream.
                            worker_stream->synchronize();
                        }
                        if (parallel)
                        {
                            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
                            ++worker.m_tasks;
                            worker.m_busy += elapsed.count();
                            std::ostringstream progress;
                            progress << label << "finished converged=" << (converged[i] ? "yes" : "no")
                                     << " elapsed_s=" << std::fixed << std::setprecision(6) << elapsed.count();
                            log_message(LogLevel::info, progress.str());
                        }
                    }
                    else
                    {
                        log_message(LogLevel::warning, label + "Work condition " + step.m_name +
                                                           " skipped because parent " +
                                                           p_steps[*parent].m_condition.m_name + " did not converge");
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
        const auto pool_start = std::chrono::steady_clock::now();
        if (!parallel)
        {
            run(0);
        }
        else
        {
            std::vector<std::thread> workers;
            workers.reserve(this->m_workers.size());
            try
            {
                for (size_t i = 0; i < this->m_workers.size(); ++i)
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
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - pool_start;
            for (size_t i = 0; i < this->m_workers.size(); ++i)
            {
                std::ostringstream summary;
                summary << "[worker=" << i + 1 << " device=" << this->m_workers[i]->get_device()
                        << "] tasks=" << stats[i].m_tasks << " busy_s=" << std::fixed << std::setprecision(6)
                        << stats[i].m_busy << " pool_s=" << elapsed.count();
                log_message(LogLevel::info, summary.str());
            }
        }
    }
} // namespace torchfea
