#pragma once

#include "energy_provider.h"

#include <memory>

namespace torchfea
{
    class BaseLoad;

    class BaseLoadRuntime;

    /// Heterogeneous base of a work condition's continuous inputs.
    struct LoadParameters : ComponentParameters
    {
        using Model = BaseLoad; ///< Model interface using these inputs.

        /// Freezes the load targets for a saved work condition without retaining the analysis graph.
        ///
        /// @return Independent CPU parameters without a computation graph for result snapshots.
        virtual std::shared_ptr<const LoadParameters> detached_copy() const = 0;
    };

    /// Persistent target definition and factory for one load type.
    struct LoadDefinition : ComponentDefinition
    {
        using Model = BaseLoad; ///< Model interface created by this definition.
        using Parent = Assembly; ///< Direct model owner.

        /// Creates the concrete load selected by the dynamic type of this definition.
        ///
        /// @return Model selected by this definition in a heterogeneous collection.
        virtual std::shared_ptr<BaseLoad> create_component() const = 0;

        /// Creates the selected load model and assigns its initial working parameters before device preparation.
        ///
        /// @param[in] p_parameters Initial working inputs of the concrete load type.
        /// @return Load initialized with an independent, graph-connected copy of the inputs.
        std::shared_ptr<BaseLoad> create_component(const LoadParameters &p_parameters) const;
    };

    /// Standalone external contributions and continuation rules of one prepared load.
    class BaseLoadRuntime : public EnergyProvider
    {
    public:
        using Model = BaseLoad; ///< Model interface preparing this runtime.

        /// Selects the calculation device without reading coordinates or evaluating geometry.
        ///
        /// @param[in] p_device Device of the assembly snapshot.
        explicit BaseLoadRuntime(torch::Device p_device) { this->m_device = resolve_device(p_device); }

        /// Resolves the load geometry once after numbering and consumes its captured initial inputs.
        ///
        /// @param[in] p_runtime Numbered assembly with its part and placement geometry ready.
        virtual void prepare_geometry(const AssemblyRuntime &p_runtime) = 0;

        /// Creates private continuation state referencing this load's prepared geometry.
        ///
        /// @return Worker-owned load runtime.
        virtual std::unique_ptr<BaseLoadRuntime> create_worker_runtime() const = 0;

        /// Copies one work condition's inputs into the prepared load runtime.
        ///
        /// @param[in] p_parameters Current interpolated load inputs, copied with their input graphs.
        virtual void set_work_condition(const LoadParameters &p_parameters) = 0;

        /// Enables differentiation of this worker's current load parameters.
        ///
        /// @return Flat leaf tensor backing this load's parameters in Jacobian column order.
        virtual torch::Tensor enable_parameter_gradients()
        {
            TORCH_CHECK(this->m_parameter_values.defined(), "Apply the load parameters before differentiation.");
            this->m_parameter_values = this->m_parameter_values.detach().clone().requires_grad_(true);
            return this->m_parameter_values;
        }

        /// Interpolates absolute load parameters from the parent to the target condition.
        ///
        /// @param[in] p_start Parent's parameters, null at the root.
        /// @param[in] p_target Target parameters for this step.
        /// @param[in] p_alpha Absolute progress in [0,1].
        /// @return Valid parameters for the current trial increment.
        virtual std::shared_ptr<const LoadParameters> interpolate_parameters(const LoadParameters *p_start,
                                                                             const LoadParameters &p_target,
                                                                             double p_alpha) const = 0;

    protected:
        torch::Tensor m_parameter_values; ///< Current flattened inputs in Jacobian column order.

        /// Checks the field size and converts the input to the flat format used by the load Jacobian.
        ///
        /// @param[in] p_value Floating input field on the model device.
        /// @param[in] p_size Number of entries in this field.
        /// @return Flat float64 field on the worker device with autograd history.
        torch::Tensor _field(const torch::Tensor &p_value, int64_t p_size) const;
    };

    /// Load model inputs preparing standalone numerical runtimes.
    class BaseLoad : public Component, public std::enable_shared_from_this<BaseLoad>
    {
    public:
        using Model = BaseLoad; ///< Heterogeneous model interface.
        using Definition = LoadDefinition; ///< Family topology.
        using Parameters = LoadParameters; ///< Family inputs.
        using Runtime = BaseLoadRuntime; ///< Family runtime.

        /// Allows destruction through the BaseLoad interface.
        virtual ~BaseLoad() = default;

        /// Reads the persistent definition independently of the model's working parameters.
        ///
        /// @return Definition of this load model.
        virtual const LoadDefinition &get_definition() const override = 0;

        /// Locates the owning assembly without extending its lifetime.
        ///
        /// @return Weak parent reference, empty before binding or expired after the owner is released.
        std::weak_ptr<const Assembly> get_parent() const noexcept { return this->m_parent; }

        /// Records a weak link to the owning assembly after the model tree is complete.
        ///
        /// @param[in] p_parent Direct owner in the completed model tree.
        virtual void bind_parent(std::weak_ptr<const Assembly> p_parent)
        {
            this->m_parent = std::move(p_parent);
        }

        /// Borrows the prepared load calculations for runtime ownership transfer.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Mutable runtime borrowed until the next build on this device or model destruction.
        virtual BaseLoadRuntime &get_runtime(torch::Device p_device = torch::kCPU) override = 0;

        /// Borrows the load calculations without accessing model inputs.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Read-only runtime borrowed until the next build on this device or model destruction.
        virtual const BaseLoadRuntime &get_runtime(torch::Device p_device = torch::kCPU) const override = 0;

        /// Registers a lightweight load runtime before Assembly assigns coordinate ranges.
        ///
        /// @param[in] p_device Target device.
        /// @return Unprepared runtime shared with the assembly.
        virtual std::shared_ptr<BaseLoadRuntime> create_runtime(torch::Device p_device) = 0;

        /// Prepares a standalone load against an already numbered assembly.
        ///
        /// @param[in] p_runtime Assembly with prepared geometry and coordinate ranges.
        /// @return Fully prepared load snapshot.
        std::shared_ptr<BaseLoadRuntime> build_runtimes(const AssemblyRuntime &p_runtime);

    private:
        std::weak_ptr<const Assembly> m_parent; ///< Direct model owner.
    };

    inline std::shared_ptr<BaseLoad> LoadDefinition::create_component(const LoadParameters &p_parameters) const
    {
        const auto load = this->create_component();
        TORCH_CHECK(load, "Missing load model.");
        load->set_parameters(p_parameters);
        return load;
    }
}  // namespace torchfea
