#pragma once

#include <ATen/core/grad_mode.h>
#include <torch/types.h>

#include <utility>

namespace torchfea
{
    class AssemblyRuntime;

    /// Persistent topology and component references represented by standard-library data.
    struct ComponentDefinition
    {
        /// Releases the component definition.
        virtual ~ComponentDefinition() = default;
    };

    /// Base of model input records whose tensor fields use independent CPU storage.
    struct ComponentParameters
    {
        /// Releases the tensor-only parameter record.
        virtual ~ComponentParameters() = default;

    protected:
        /// Copies an optional tensor to CPU while preserving its autograd history.
        ///
        /// @param[in] p_value Input tensor, optionally undefined for an omitted parameter.
        /// @return Independent CPU storage retaining the input's dtype and autograd history.
        static torch::Tensor _clone_tensor(const torch::Tensor &p_value)
        {
            const at::AutoGradMode guard(true);
            return p_value.defined() ? p_value.to(torch::kCPU).clone() : torch::Tensor{};
        }
    };

    /// Parameter record of a component with no continuous inputs.
    struct EmptyParameters final : ComponentParameters
    {
        /// Copies each parameter field into independent tensor storage.
        ///
        /// @return Empty independent parameter record.
        EmptyParameters clone() const
        {
            return {};
        }
    };

    /// Calculation protocol independent of model definitions and parameter records.
    class ComponentRuntime
    {
    public:
        /// Releases a calculation runtime through its shared protocol.
        virtual ~ComponentRuntime() = default;

        /// Counts the full-coordinate degrees of freedom owned by this runtime.
        ///
        /// @return Number of owned full coordinates, zero for contribution-only runtimes.
        virtual int get_num_rgc_dofs() const
        {
            return 0;
        }

        /// Updates the independent-coordinate requirements of this runtime.
        ///
        /// @param[in,out] p_mask Boolean full-coordinate mask updated at runtime-owned indices.
        virtual void set_required_DoFs(torch::Tensor &p_mask) const
        {
        }
    };

    /// Runtime of a component with no cached calculations.
    struct EmptyRuntime final : ComponentRuntime
    {
    };

    /// Shared protocol for editing a component and refreshing its runtime.
    class Component
    {
    public:
        /// Releases the component and its owned resources.
        virtual ~Component() = default;

        /// Provides the current topology and referenced component names.
        ///
        /// @return Persistent topology and references.
        virtual const ComponentDefinition &get_definition() const = 0;

        /// Replaces the definition for the next runtime update.
        ///
        /// @param[in,out] p_definition Same concrete definition, transferring owned inputs with std::move.
        virtual void set_definition(ComponentDefinition &&p_definition) = 0;

        /// Stores parameter inputs of the expected type for the next runtime update.
        ///
        /// @param[in] p_parameters Parameter record of the expected concrete type.
        virtual void set_parameters(const ComponentParameters &p_parameters) = 0;

        /// Refreshes geometry, named references and caches for this component.
        ///
        /// @param[in] p_runtime Current runtime resolving named targets.
        virtual void update(const AssemblyRuntime &p_runtime) = 0;
    };

    /// Owns a definition, tensor-only parameter record and component-local runtime.
    /// @tparam D Persistent definition type.
    /// @tparam P Parameter record providing a field-wise clone operation.
    /// @tparam R Runtime cache type.
    /// @tparam B Component category.
    template <class D, class P, class R, class B = Component>
    class TypedComponent : public B
    {
    public:
        /// Constructs a component with isolated parameter fields and its own runtime.
        ///
        /// @param[in] p_definition Persistent topology and references.
        /// @param[in] p_parameters Tensor-only record copied into independent storage.
        explicit TypedComponent(D p_definition, const P &p_parameters = {})
            : m_definition(std::move(p_definition)), m_parameters(p_parameters.clone())
        {
        }

        /// Provides the current topology and referenced component names.
        ///
        /// @return Persistent topology and references.
        const D &get_definition() const final
        {
            return this->m_definition;
        }

        /// Replaces the definition for the next runtime update.
        ///
        /// @param[in,out] p_definition Same concrete definition, transferring owned inputs with std::move.
        void set_definition(ComponentDefinition &&p_definition) final
        {
            auto *definition = dynamic_cast<D *>(&p_definition);
            TORCH_CHECK(definition, "Unexpected component definition type.");
            this->m_definition = std::move(*definition);
        }

        /// Copies the current parameter record for external queries.
        ///
        /// @return Parameter record with independent CPU tensor storage and preserved autograd history.
        P get_parameters() const
        {
            return this->m_parameters.clone();
        }

        /// Copies model inputs without changing the currently prepared runtime.
        ///
        /// @param[in] p_parameters New record of the same concrete parameter type.
        void set_parameters(const ComponentParameters &p_parameters) final
        {
            const auto *parameters = dynamic_cast<const P *>(&p_parameters);
            TORCH_CHECK(parameters, "Unexpected component parameter type.");
            this->m_parameters = parameters->clone();
        }

        /// Borrows the runtime storage for preparation, ownership transfer or explicit state updates.
        ///
        /// @return Mutable storage borrowed until model destruction; prepare it before calculation.
        virtual R &get_runtime() final
        {
            return this->m_runtime;
        }

        /// Borrows the prepared runtime storage without reading model parameter inputs.
        ///
        /// @return Read-only storage borrowed until model destruction; copy shared handles to retain
        /// snapshots.
        virtual const R &get_runtime() const final
        {
            return this->m_runtime;
        }

        /// Refreshes geometry, named references and caches for this component.
        ///
        /// @param[in] p_runtime Runtime resolving named references for this component.
        void update(const AssemblyRuntime &p_runtime) override
        {
        }

    protected:
        /// Borrows model inputs while preparing runtime copies or derived caches.
        ///
        /// @return Read-only input record; numerical evaluations use prepared runtime values.
        const P &_get_parameters() const
        {
            return this->m_parameters;
        }

    private:
        D m_definition;  ///< Persistent topology and references.
        P m_parameters;  ///< Tensor-only inputs with independent, graph-connected CPU storage.
        R m_runtime;     ///< Caches owned by this computation component.
    };
}  // namespace torchfea
