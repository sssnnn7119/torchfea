#pragma once

#include "energy_provider.h"

#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <string_view>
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

        /// Writes the shared load type name and validated work-condition vector.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Reads the load type and its flat work-condition values.
        /// @param[in,out] p_in Archive member positioned at the load type name.
        /// @return Validated parameter record, or an empty pointer for an unknown type.
        static std::shared_ptr<const LoadParameters> deserialize(archive::Reader &p_in);

        /// @return Type name shared by the archive and C API.
        virtual std::string_view get_type() const noexcept = 0;

        /// Checks the flat work-condition vector against the concrete load layout.
        virtual void check_values() const = 0;

        /// @param[in] p_device Destination for the independent values, CPU for result snapshots.
        /// @return A parameter record without a computation graph.
        virtual std::shared_ptr<const LoadParameters> detached_copy(torch::Device p_device = torch::kCPU) const = 0;

    protected:
        /// Copies the flat fields directly to their destination without linking to the input graph.
        /// @tparam T Concrete load parameter record.
        /// @param[in] p_device Device for the copied values.
        /// @return Independent record, preserving an unset parameter vector.
        template <class T> std::shared_ptr<const LoadParameters> _detached_copy(const torch::Device p_device) const
        {
            auto copy = std::make_shared<T>();
            copy->m_values = this->m_values.defined()
                                 ? this->m_values.detach().to(p_device, this->m_values.scalar_type(), false, true)
                                 : torch::Tensor{};
            return copy;
        }

        /// Checks the dtype, rank and length of the parameter vector.
        /// @param[in] p_count Number of required entries.
        /// @param[in] p_optional_length Whether a spring may append its unloaded length.
        void _check_values(int64_t p_count, bool p_optional_length = false) const;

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
    struct LoadDefinition : TaggedDefinition
    {
        using Model = BaseLoad;  ///< Model interface created by this definition.
        using Parent = Assembly; ///< Direct model owner.

        /// Creates the concrete load selected by the dynamic type of this definition.
        ///
        /// @return Model selected by this definition in a heterogeneous collection.
        std::shared_ptr<BaseLoad> create_component() const { return this->clone()->_create_component(); }

        /// @return Independent snapshot of the concrete definition and all child inputs.
        virtual std::shared_ptr<const LoadDefinition> clone() const = 0;

        /// Registers a load's definition reader and work-condition parameter factory before archive use.
        /// @tparam D Concrete definition specifying its work-condition parameter type.
        /// @return True when the load type name is nonempty and newly registered.
        template <class D> static bool register_type()
        {
            const std::string_view type = D::m_type;
            /// @return A parameter record ready to receive the archived values.
            const auto create_parameters = [] { return std::make_shared<typename D::Parameters>(); };
            return !type.empty() && _registry().emplace(type, Registration{D::read_fields, create_parameters}).second;
        }

        /// Reads the type name and the corresponding definition fields.
        /// @param[in,out] p_in Archive member positioned at the type name.
        /// @return Concrete definition, or an empty pointer for an unknown type.
        static std::shared_ptr<const LoadDefinition> deserialize(archive::Reader &p_in);

    private:
        /// @return Component sharing this already frozen definition.
        virtual std::shared_ptr<BaseLoad> _create_component() const = 0;

        friend class Assembly;

        /// Archive operations selected by one stable load type name.
        struct Registration
        {
            std::function<std::shared_ptr<const LoadDefinition>(archive::Reader &)>
                m_read_fields;                                                    ///< Definition fields.
            std::function<std::shared_ptr<LoadParameters>()> m_create_parameters; ///< Work-condition inputs.
        };

        /// @return Registered definition readers and parameter factories keyed by load type.
        static std::map<std::string, Registration> &_registry();

        friend struct LoadParameters;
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
