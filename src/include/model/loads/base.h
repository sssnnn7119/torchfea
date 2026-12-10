#pragma once
#include "model/energy_provider.h"
namespace torchfea
{
    class BaseLoad;
    /// Persistent target definition and factory for one load type.
    struct LoadDefinition : ComponentDefinition
    {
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
        /// @param[in] p_start Parent's parameters, null at the root.
        /// @param[in] p_target Target parameters for this step.
        /// @param[in] p_alpha Absolute progress in [0,1].
        /// @return Valid parameters for the current trial increment.
        virtual std::shared_ptr<const LoadParameters> interpolate_parameters(const LoadParameters *p_start,
                                                                             const LoadParameters &p_target,
                                                                             double p_alpha) const = 0;
    };
}  // namespace torchfea
