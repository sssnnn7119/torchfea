#pragma once

#include <ATen/core/grad_mode.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <c10/util/TypeIndex.h>
#include <torch/types.h>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace torchfea
{
    namespace archive
    {
        struct Writer;
        class Reader;
    }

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
        /// Copies an optional tensor to CPU and severs its connection to the source computation graph.
        ///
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
        /// Creates an empty record for model initialization.
        ///
        /// @return Empty independent initial parameter record.
        EmptyParameters detached() const
        {
            return {};
        }

        /// Creates an empty record for a working parameter copy.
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

    private:
        /// Prepares geometry and calculation caches once after numbering. Data-only snapshots need no work.
        virtual void initialize() {}

        friend class AssemblyRuntime;
        friend class PartRuntime;
    };

    /// Calculation protocol independent of model definitions and parameter records.
    class ComponentRuntime : public Runtime
    {
    public:
        /// Releases a calculation runtime through its shared protocol.
        ~ComponentRuntime() override = default;

        /// Declares the size of this runtime's full-coordinate block before AssemblyRuntime assigns offsets.
        ///
        /// @return Number of owned coordinates, zero for components that only act on other blocks.
        virtual uint64_t get_num_rgc_dofs() const { return 0; }

        /// Updates the assembly's selection of independent coordinates after RGC ranges have been assigned. The
        /// default leaves the mask unchanged.
        ///
        /// @param[in,out] p_mask CPU boolean mask. True keeps a coordinate in GC, false eliminates it.
        virtual void set_required_DoFs(torch::Tensor &p_mask) const {}

        /// Locates the component's own block when slicing a full displacement vector.
        ///
        /// @return Zero-based [start, end) offsets. Equal endpoints denote an empty block.
        std::pair<int64_t, int64_t> get_rgc_slice() const noexcept
        {
            return this->m_rgc_slice;
        }

    protected:
        /// Locks the owner while resolving sibling components during numbering or initialization.
        ///
        /// @return Assembly snapshot kept alive for the duration of this lookup.
        /// @throws c10::Error If no live assembly owns this component.
        std::shared_ptr<const AssemblyRuntime> get_assembly_runtime() const
        {
            const auto assembly = this->m_assembly_runtime.lock();
            TORCH_CHECK(assembly, "The assembly runtime is unbound or has expired.");
            return assembly;
        }

    private:
        std::weak_ptr<const AssemblyRuntime> m_assembly_runtime; ///< Non-owning link for sibling lookups.
        std::pair<int64_t, int64_t> m_rgc_slice{0, 0}; ///< Assigned offsets in the assembly RGC tensor.

        /// Links a direct assembly child to its owning device tree before coordinate numbering.
        ///
        /// @param[in] p_assembly_runtime Weak link to the assembly that owns this component.
        void bind_assembly(std::weak_ptr<const AssemblyRuntime> p_assembly_runtime)
        {
            this->m_assembly_runtime = std::move(p_assembly_runtime);
        }

        friend class AssemblyRuntime;
        friend class Assembly;
    };

    /// Common base for persistent model definitions.
    struct ComponentDefinition
    {
        /// Allows destruction through the ComponentDefinition interface.
        virtual ~ComponentDefinition() = default;

    protected:
        /// Stores a concrete child without slicing its definition.
        /// @param[in,out] p_children Definitions owned by the parent.
        /// @param[in] p_definition Child value moved into shared storage.
        /// @param[in] p_name Optional explicit name, unique within this collection.
        /// @return Name assigned to the child.
        template <class Base, class D>
        static std::string _add(std::map<std::string, std::shared_ptr<const Base>> &p_children,
                                D &&p_definition, std::string p_name)
        {
            if (p_name.empty())
            {
                constexpr auto type = c10::util::get_fully_qualified_type_name<D>();
                constexpr auto name = type.substr(type.find_last_of(": ") + 1);
                constexpr std::string_view suffix = "Definition";
                constexpr auto prefix = name.ends_with(suffix) ? name.substr(0, name.size() - suffix.size()) : name;
                std::size_t index = 0;
                do
                {
                    p_name = std::string(prefix) + "_" + std::to_string(index++);
                } while (p_children.contains(p_name));
            }
            TORCH_CHECK(!p_children.contains(p_name), "Duplicate definition: ", p_name);
            p_children.emplace(p_name, std::make_shared<D>(std::move(p_definition)));
            return p_name;
        }
    };

    /// Common lifetime and device snapshot operations of all model components.
    class Component
    {
    public:
        /// Keeps the model identity stable by disabling copy construction.
        Component(const Component &) = delete;

        /// Disallows assignment so references to the existing model remain valid.
        Component &operator=(const Component &) = delete;

        /// Allows destruction through the Component interface.
        virtual ~Component() = default;

        /// Provides the persistent model inputs separately from the editable parameter copies.
        ///
        /// @return Persistent inputs retained by this model.
        virtual const ComponentDefinition &get_definition() const = 0;

        /// Updates the model inputs used to prepare future runtimes. Existing runtimes keep their data.
        ///
        /// @param[in] p_parameters Independent working inputs of the concrete type.
        virtual void set_parameters(const ComponentParameters &p_parameters) = 0;

        /// Accesses the model's device-specific calculation data.
        ///
        /// @param[in] p_device Device on which the snapshot was prepared.
        /// @return Mutable snapshot borrowed until the next build on this device.
        virtual Runtime &get_runtime(torch::Device p_device = torch::kCPU) = 0;

        /// Accesses the model's device-specific calculation data.
        ///
        /// @param[in] p_device Device on which the snapshot was prepared.
        /// @return Read-only snapshot borrowed until the next build on this device.
        virtual const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const = 0;

        /// Releases the device snapshots of this subtree.
        virtual void clear_runtimes() = 0;

    protected:
        /// Initializes a model without any device-specific state.
        Component() = default;
    };
} // namespace torchfea
