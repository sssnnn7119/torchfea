#pragma once

#include <ATen/core/grad_mode.h>
#include <torch/types.h>

#include <optional>
#include <utility>
#include <unordered_map>
#include <c10/core/impl/VirtualGuardImpl.h>

namespace torchfea
{
    class AssemblyRuntime;

    /// Retrieves the calculation device of an assembly being prepared.
    ///
    /// @param[in] p_context Source assembly runtime.
    /// @return Concrete calculation device.
    torch::Device assembly_device(const AssemblyRuntime &p_context);

    /// Resolves geometry for one component device, including an assembly currently under construction.
    ///
    /// @param[in] p_context Source assembly runtime.
    /// @param[in] p_device Registered component device.
    /// @return Assembly runtime supplying geometry on the specified device.
    const AssemblyRuntime &assembly_context(const AssemblyRuntime &p_context, torch::Device p_device);

    /// Resolves aliases before using a device as a runtime registry key.
    ///
    /// @param[in] p_device Requested calculation device.
    /// @return CPU or an accelerator with a concrete device index.
    inline torch::Device runtime_device(torch::Device p_device)
    {
        if (p_device.is_cpu())
        {
            return torch::Device(torch::kCPU);
        }
        return p_device.has_index() ? p_device : c10::impl::VirtualGuardImpl(p_device.type()).getDevice();
    }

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

    /// Device identity of a prepared calculation snapshot.
    class Runtime
    {
    public:
        /// Reports the concrete device on which this snapshot was prepared.
        ///
        /// @return Calculation device of the runtime.
        torch::Device get_device() const
        {
            return this->m_device;
        }

    protected:
        torch::Device m_device{torch::kCPU}; ///< Device of the prepared tensors.
    };

    /// Calculation protocol independent of model definitions and parameter records.
    class ComponentRuntime : public Runtime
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
    };

    /// Model component whose calculations resolve named assembly targets.
    class AssemblyComponent : public Component
    {
    public:
        /// Refreshes geometry, named references and caches for this component.
        ///
        /// @param[in] p_runtime Current runtime resolving named targets.
        virtual void build_runtimes(const AssemblyRuntime &p_runtime) = 0;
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

        /// Borrows the runtime slot for preparation or ownership transfer.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Mutable slot for the specified device.
        virtual R &get_runtime(torch::Device p_device = torch::kCPU) final
        {
            return this->m_runtimes.at(runtime_device(p_device));
        }

        /// Retrieves a previously prepared snapshot for a specific device.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Read-only slot for the specified device.
        virtual const R &get_runtime(torch::Device p_device = torch::kCPU) const final
        {
            return this->m_runtimes.at(runtime_device(p_device));
        }

    protected:
        /// Prepares all existing slots and an optional additional device before publishing any changes.
        ///
        /// @tparam Prepare Callable producing one complete runtime for the requested device.
        /// @param[in] p_device Optional additional device. The first update defaults to CPU.
        /// @param[in] p_prepare Builds a snapshot from the model inputs and device-specific context.
        template <class Prepare>
        void _build_runtimes(std::optional<torch::Device> p_device, Prepare p_prepare)
        {
            std::unordered_map<torch::Device, R> prepared;
            for (const auto &[device, slot] : this->m_runtimes)
            {
                prepared.emplace(device, p_prepare(device));
            }
            if (p_device || prepared.empty())
            {
                const auto device = runtime_device(p_device.value_or(torch::kCPU));
                if (!prepared.contains(device))
                {
                    prepared.emplace(device, p_prepare(device));
                }
            }
            // Transfer new map nodes first, then replace existing values at their stable addresses.
            this->m_runtimes.merge(prepared);
            for (auto &[device, slot] : prepared)
            {
                this->m_runtimes.at(device) = std::move(slot);
            }
        }

        /// Publishes a dependency prepared for one assembly device.
        ///
        /// @param[in] p_device Assembly device being rebuilt.
        /// @param[in] p_slot Fresh snapshot for that device.
        void _publish_runtime(torch::Device p_device, R p_slot)
        {
            this->m_runtimes.insert_or_assign(p_device, std::move(p_slot));
        }

        /// Borrows model inputs while preparing runtime copies or derived caches.
        ///
        /// @return Read-only input record; numerical evaluations use prepared runtime values.
        const P &_get_parameters() const
        {
            return this->m_parameters;
        }

    private:
        D m_definition;                                  ///< Persistent topology and references.
        P m_parameters;                                  ///< Tensor-only inputs with independent, graph-connected CPU storage.
        std::unordered_map<torch::Device, R> m_runtimes; ///< Calculation caches indexed by device.
    };

    /// Components that prepare their runtime from named assembly dependencies.
    /// @tparam D Persistent definition.
    /// @tparam P Tensor-only parameters.
    /// @tparam R Calculation runtime.
    /// @tparam B Assembly component category.
    template <class D, class P, class R, class B = AssemblyComponent>
    class TypedAssemblyComponent : public TypedComponent<D, P, R, B>
    {
    public:
        using TypedComponent<D, P, R, B>::TypedComponent;

        /// Refreshes all registered devices and includes the supplied assembly's device.
        ///
        /// @param[in] p_runtime Assembly context providing device-specific geometry.
        void build_runtimes(const AssemblyRuntime &p_runtime) final
        {
            this->_build_runtimes(assembly_device(p_runtime), [&](torch::Device device)
                                   {
                const auto &context = assembly_context(p_runtime, device);
                return R(this->get_definition(), this->_get_parameters(), context); });
        }
    };
} // namespace torchfea
