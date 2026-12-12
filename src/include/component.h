#pragma once

#include <ATen/core/grad_mode.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <torch/types.h>

#include <functional>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>

namespace torchfea
{
    class AssemblyRuntime;

    class Assembly;

    class Part;

    class BaseElement;

    /// Resolves aliases before using a device as a runtime registry key.
    ///
    /// @param[in] p_device Requested calculation device.
    /// @return CPU or an accelerator with a concrete device index.
    inline torch::Device resolve_device(torch::Device p_device)
    {
        if (p_device.is_cpu())
        {
            return torch::Device(torch::kCPU);
        }
        return p_device.has_index() ? p_device : c10::impl::VirtualGuardImpl(p_device.type()).getDevice();
    }

    /// Base of model input records whose tensor fields use independent CPU storage.
    struct ComponentParameters
    {
        /// Releases the tensor-only parameter record.
        virtual ~ComponentParameters() = default;

    protected:
        /// @param[in] p_value Optional input tensor.
        /// @return A detached view, or an undefined tensor if the input is absent.
        static torch::Tensor _detach_tensor(const torch::Tensor &p_value)
        {
            return p_value.defined() ? p_value.detach() : torch::Tensor{};
        }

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
    struct EmptyParameters : ComponentParameters
    {
        /// @return Empty independent initial parameter record.
        EmptyParameters detached() const
        {
            return {};
        }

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
        /// Releases the concrete device snapshot.
        virtual ~Runtime() = default;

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
        ~ComponentRuntime() override = default;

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

    /// Common base for persistent model definitions.
    struct ComponentDefinition
    {
        virtual ~ComponentDefinition() = default;
    };

    /// Common lifetime and device snapshot operations of all model components.
    class Component
    {
    public:
        Component(const Component &) = delete;
        Component &operator=(const Component &) = delete;
        virtual ~Component() = default;

        /// @return Persistent inputs retained by this model.
        virtual const ComponentDefinition &get_definition() const = 0;

        /// @param[in] p_parameters Independent working inputs of the concrete type.
        virtual void set_parameters(const ComponentParameters &p_parameters) = 0;

        /// @param[in] p_device Device on which the snapshot was prepared.
        /// @return Mutable snapshot borrowed until the next build on this device.
        virtual Runtime &get_runtime(torch::Device p_device = torch::kCPU) = 0;

        /// @param[in] p_device Device on which the snapshot was prepared.
        /// @return Read-only snapshot borrowed until the next build on this device.
        virtual const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const = 0;

        /// Binds direct children to their owner and continues through the subtree.
        virtual void bind_parents() {}

        /// Releases the device snapshots of this subtree.
        virtual void clear_runtimes() = 0;

    protected:
        Component() = default;
    };
} // namespace torchfea
