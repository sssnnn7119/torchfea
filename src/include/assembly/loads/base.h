#pragma once

#include "energy_provider.h"

#include <memory>

namespace torchfea
{
    class BaseLoad;
    class BaseLoadRuntime;

    /// Persistent target definition and factory for one load type.
    struct LoadDefinition : ComponentDefinition
    {
        /// Constructs the CPU model for this assembly definition.
        ///
        /// @return Model owned by the assembly across device preparations.
        virtual std::unique_ptr<BaseLoad> create_component() const = 0;
    };

    /// Heterogeneous base of a work condition's continuous inputs.
    struct LoadParameters : ComponentParameters
    {
    };

    /// Standalone external contributions and continuation rules of one prepared load.
    class BaseLoadRuntime : public EnergyProvider
    {
    public:
        /// Creates private continuation state referencing this load's prepared geometry.
        ///
        /// @return Worker-owned load runtime.
        virtual std::unique_ptr<BaseLoadRuntime> create_worker_runtime() const = 0;

        /// Copies one work condition's inputs into the prepared load runtime.
        ///
        /// @param[in] p_parameters Current interpolated load inputs, copied with their input graphs.
        virtual void set_work_condition(const LoadParameters &p_parameters) = 0;

        /// Interpolates absolute load parameters from the parent to the target condition.
        ///
        /// @param[in] p_start Parent's parameters, null at the root.
        /// @param[in] p_target Target parameters for this step.
        /// @param[in] p_alpha Absolute progress in [0,1].
        /// @return Valid parameters for the current trial increment.
        virtual std::shared_ptr<const LoadParameters> interpolate_parameters(const LoadParameters *p_start,
                                                                             const LoadParameters &p_target,
                                                                             double p_alpha) const = 0;
    };

    /// Load model inputs preparing standalone numerical runtimes.
    class BaseLoad : public AssemblyComponent<BaseLoadRuntime>
    {
    public:
        /// Borrows the prepared load calculations for runtime ownership transfer.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Mutable runtime borrowed until the next build on this device or model destruction.
        virtual BaseLoadRuntime &get_runtime(torch::Device p_device = torch::kCPU) = 0;

        /// Borrows the load calculations without accessing model inputs.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Read-only runtime borrowed until the next build on this device or model destruction.
        virtual const BaseLoadRuntime &get_runtime(torch::Device p_device = torch::kCPU) const = 0;
    };
}  // namespace torchfea
