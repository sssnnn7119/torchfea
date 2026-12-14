#pragma once

#include "energy_provider.h"

#include <initializer_list>
#include <memory>
#include <utility>

namespace torchfea
{
    class BaseLoad;

    /// Heterogeneous base of a work condition's continuous inputs.
    struct LoadParameters : ComponentParameters
    {
        using Model = BaseLoad; ///< Model interface using these inputs.

        torch::Tensor m_values; ///< Flat float64 fields in load-Jacobian column order.

        /// Creates a target with no supplied fields.
        LoadParameters() = default;

        /// Copies the flat storage while preserving the input graph.
        /// @param[in] p_source Source condition parameters.
        LoadParameters(const LoadParameters &p_source) : m_values(_clone_tensor(p_source.m_values)) {}

        /// Transfers the flat storage.
        LoadParameters(LoadParameters &&) noexcept = default;

        /// Replaces the flat storage with an independent differentiable copy.
        /// @param[in] p_source Source condition parameters.
        /// @return Updated parameters.
        LoadParameters &operator=(const LoadParameters &p_source)
        {
            this->m_values = _clone_tensor(p_source.m_values);
            return *this;
        }

        /// Transfers the flat storage into this record.
        LoadParameters &operator=(LoadParameters &&) noexcept = default;

        /// @return Independent CPU parameters without a computation graph for result snapshots.
        virtual std::shared_ptr<const LoadParameters> detached_copy() const = 0;

    protected:
        /// Packs the supplied fields in Jacobian order into independent CPU storage.
        /// @param[in] p_fields Input tensors paired with their expected number of entries.
        /// @param[in] p_optional_last Whether the final scalar may be omitted.
        void _pack(std::initializer_list<std::pair<torch::Tensor, int64_t>> p_fields, bool p_optional_last = false);

        /// Reads a named field without exposing a writable view of the flat storage.
        /// @param[in] p_start First entry in the Jacobian.
        /// @param[in] p_count Field width, one for a scalar.
        /// @return Independent scalar or vector, undefined for an omitted field.
        torch::Tensor _get_field(int64_t p_start, int64_t p_count) const;

        /// Replaces a field without modifying tensors retained by earlier computations.
        /// @param[in] p_start First entry in the Jacobian.
        /// @param[in] p_count Number of entries in the field.
        /// @param[in] p_value Replacement input.
        /// @param[in] p_required Number of entries preceding any optional trailing scalar.
        void _set_field(int64_t p_start, int64_t p_count, const torch::Tensor &p_value, int64_t p_required);
    };

    /// Persistent target definition and factory for one load type.
    struct LoadDefinition : ComponentDefinition
    {
        using Model = BaseLoad;  ///< Model interface created by this definition.
        using Parent = Assembly; ///< Direct model owner.

        /// Creates the concrete load selected by the dynamic type of this definition.
        ///
        /// @return Model selected by this definition in a heterogeneous collection.
        virtual std::shared_ptr<BaseLoad> create_component() const = 0;
    };

    /// Geometry and response of a load whose values belong to the work condition.
    class BaseLoad : public AssemblyMember, public EnergyProvider, public std::enable_shared_from_this<BaseLoad>
    {
    public:
        using Model = BaseLoad;            ///< Heterogeneous model interface.
        using Definition = LoadDefinition; ///< Family topology.
        using Parameters = LoadParameters; ///< Family inputs.

        /// Creates a device-local component without copying immutable inputs.
        /// @param[in] p_device Target device.
        /// @return Concrete component for the selected device.
        virtual std::shared_ptr<BaseLoad> shallow_copy(torch::Device p_device) const = 0;

        /// Allows destruction through the BaseLoad interface.
        virtual ~BaseLoad() = default;

        /// Reads the selection defining this load.
        ///
        /// @return Definition of this load model.
        virtual const LoadDefinition &get_definition() const override = 0;

        /// @return Whether a work condition is bound to this load.
        bool has_parameters() const noexcept { return !this->m_parameters.expired(); }

        /// Copies the applied fields in load-Jacobian column order.
        /// @return Independent flat values on the worker device, retaining the input graph.
        torch::Tensor get_parameter_values() const
        {
            const at::AutoGradMode guard(true);
            return this->_get_values().clone();
        }

        /// Prepares the load values for one trial increment.
        /// @param[in] p_start Parent targets, null at a root.
        /// @param[in] p_target Absolute targets for this step.
        /// @param[in] p_alpha Progress from parent to target.
        /// @return Independent parameters for the worker's current condition.
        virtual std::shared_ptr<LoadParameters> interpolate_parameters(const LoadParameters *p_start,
                                                                       const LoadParameters &p_target,
                                                                       double p_alpha) const = 0;

    protected:
        /// Borrows active values for internal evaluation and keeps the tensor storage alive.
        /// @return Flat values from the bound work condition.
        torch::Tensor _get_values() const
        {
            const auto parameters = this->m_parameters.lock();
            TORCH_CHECK(parameters, "Apply the load before reading its parameters.");
            return parameters->m_values;
        }

    private:
        std::weak_ptr<const LoadParameters> m_parameters; ///< Active condition owned by this worker.

        friend class Assembly;
    };
} // namespace torchfea
