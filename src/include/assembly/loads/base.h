#pragma once

#include "energy_provider.h"

#include <memory>

namespace torchfea
{
    class BaseLoad;

    /// Persistent target definition and factory for one load type.
    struct LoadDefinition : ComponentDefinition
    {
        /// Constructs a fresh unbound calculation component from this definition.
        ///
        /// @return Fresh load with independent runtime storage.
        virtual std::unique_ptr<BaseLoad> build() const = 0;
    };

    /// Heterogeneous base of a work condition's continuous inputs.
    struct LoadParameters : ComponentParameters
    {
    };

    /// External energy provider applying its own continuation rule.
    class BaseLoad : public EnergyProvider
    {
    public:
        using EnergyProvider::update;

        /// Copies one work condition's inputs into the prepared load runtime.
        ///
        /// @param[in] p_parameters Current interpolated load inputs, copied with their input graphs.
        virtual void update(const LoadParameters &p_parameters) = 0;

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
}  // namespace torchfea
