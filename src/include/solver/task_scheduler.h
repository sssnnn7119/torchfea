#pragma once

#include "assembly/assembly.h"

#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace torchfea
{
    /// Initial reduced displacements keyed by root work-condition name. Missing roots start at zero.
    using InitialGC = std::map<std::string, torch::Tensor>;

    /// Dispatches a work-condition tree to workers with device-local assembly workspaces.
    class TaskScheduler
    {
    public:
        /// One task. A child runs only after its parent has converged.
        struct Step
        {
            WorkCondition m_condition;      ///< Absolute target loads.
            std::optional<size_t> m_parent; ///< Parent index in registration order, empty for a root.
        };

        /// Binds workers in configuration order, sharing prepared geometry on each device.
        /// @param[in] p_devices One device for each worker.
        /// @param[in,out] p_models Prepared assemblies, one per device.
        TaskScheduler(const std::vector<torch::Device> &p_devices,
                      const std::unordered_map<torch::Device, std::shared_ptr<Assembly>> &p_models);

        /// Runs ready tasks, propagates skips and joins all workers before returning.
        /// @param[in] p_steps Tasks in registration order with parents preceding their children.
        /// @param[in] p_gc0 Initial guesses whose device streams must be ready before the first task.
        /// @param[in] p_execute Solves a step on the supplied assembly and returns its convergence flag.
        void run(const std::vector<Step> &p_steps, const InitialGC &p_gc0,
                 const std::function<bool(Assembly &, size_t, const std::string &)> &p_execute) const;

    private:
        std::vector<std::shared_ptr<Assembly>> m_workers; ///< Independent loads and displacement buffer per worker.
    };
} // namespace torchfea
