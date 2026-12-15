#pragma once

#include <ATen/core/grad_mode.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <c10/util/TypeIndex.h>
#include <torch/types.h>

#include <algorithm>
#include <cstdint>
#include <span>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace torchfea
{
    namespace archive
    {
        struct Writer;
        class Reader;
    }

    class Assembly;

    class Part;

    class BaseElement;

    /// Resolves device aliases before assigning worker models.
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
        /// Detaches an optional tensor before constructing an independent parameter record.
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
    };

    /// Common base for persistent model definitions.
    struct ComponentDefinition
    {
        /// Allows destruction through the ComponentDefinition interface.
        virtual ~ComponentDefinition() = default;

        /// Writes the definition and its children in archive order.
        ///
        /// @param[in,out] p_out Destination archive member.
        virtual void serialize(archive::Writer &p_out) const = 0;

    protected:
        /// Copies the input tensors for a numerical or differentiable model.
        /// @tparam P Concrete parameter record.
        /// @param[in] p_parameters Editable source values.
        /// @return Independent CPU values retaining their graph when gradient tracking is enabled.
        template <class P> static P _copy_parameters(const P &p_parameters)
        {
            return at::GradMode::is_enabled() ? p_parameters.clone() : p_parameters.detached();
        }

        /// Replaces each child in a copied definition with an independent snapshot.
        /// @tparam D Child definition family.
        /// @param[in,out] p_children Private map of the new parent definition.
        template <class D> static void _clone_children(std::map<std::string, std::shared_ptr<const D>> &p_children)
        {
            for (auto &[name, child] : p_children)
            {
                child = child->clone();
            }
        }

        /// Stores a concrete child without slicing its definition.
        /// @param[in,out] p_children Definitions owned by the parent.
        /// @param[in] p_definition Child value moved into shared storage.
        /// @param[in] p_name Optional explicit name, unique within this collection.
        /// @return Name assigned to the child.
        template <class Base, class D>
        static std::string _add(std::map<std::string, std::shared_ptr<const Base>> &p_children, D &&p_definition,
                                std::string p_name)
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

    /// Persistent definition identified by a type name within its component family.
    struct TaggedDefinition : ComponentDefinition
    {
        /// @return Stable type name used by model archives and the C API.
        virtual std::string_view get_type() const noexcept = 0;

        /// Writes one type name followed by the fields of the concrete definition.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const final;

    protected:
        /// Writes the fields after the type name.
        /// @param[in,out] p_out Destination archive member.
        virtual void write_fields(archive::Writer &p_out) const = 0;
    };

    /// Common model interface and calculation device.
    class Component
    {
    public:
        /// Prepares derived data after all child caches are connected.
        virtual void prepare() {}

        /// Keeps the model identity stable by disabling copy construction.
        Component(const Component &) = delete;

        /// Disallows assignment so references to the existing model remain valid.
        Component &operator=(const Component &) = delete;

        /// Allows destruction through the Component interface.
        virtual ~Component() = default;

        /// Updates the assembly's selection of independent coordinates after RGC ranges have been assigned. The
        /// default leaves the mask unchanged.
        ///
        /// @param[in,out] p_mask CPU boolean mask. True keeps a coordinate in GC, false eliminates it.
        virtual void set_required_DoFs(std::span<uint8_t> p_mask) const {}

        /// Provides the immutable input snapshot used to construct this model.
        ///
        /// @return Persistent inputs retained by this model.
        virtual const ComponentDefinition &get_definition() const = 0;

        /// @return Resolved calculation device.
        torch::Device get_device() const noexcept { return this->m_device; }

    protected:
        /// Initializes a model without any device-specific state.
        Component() = default;

        torch::Device m_device{torch::kCPU}; ///< Device of this component's calculation tensors.
    };

    /// Direct assembly member with a block in the global displacement vector.
    class AssemblyMember : public Component
    {
    public:
        /// @return Owning assembly, empty before binding or after the owner expires.
        std::weak_ptr<const Assembly> get_parent() const noexcept { return this->m_parent; }

        /// @return Number of full coordinates assigned to this model during assembly initialization.
        uint64_t get_num_rgc_dofs() const noexcept
        {
            return static_cast<uint64_t>(this->m_rgc_slice.second - this->m_rgc_slice.first);
        }

        /// Locates the component's own block when slicing a full displacement vector.
        ///
        /// @return Zero-based [start, end) offsets. Equal endpoints denote an empty block.
        std::pair<int64_t, int64_t> get_rgc_slice() const noexcept { return this->m_rgc_slice; }

    protected:
        std::weak_ptr<const Assembly> m_parent;        ///< Direct model owner.
        std::pair<int64_t, int64_t> m_rgc_slice{0, 0}; ///< Full-coordinate range assigned at initialization.

        /// Connects this member to the completed assembly.
        /// @param[in] p_parent Owner supplying the other assembly members.
        virtual void bind_parent(std::weak_ptr<const Assembly> p_parent) { this->m_parent = std::move(p_parent); }

        /// Declares the size of this model's full-coordinate block before Assembly assigns offsets.
        ///
        /// @return Number of owned coordinates, zero for components that only act on other blocks.
        virtual uint64_t _get_required_rgc_dofs() const { return 0; }

        friend class Assembly;
    };
} // namespace torchfea
