#pragma once

#include <ATen/core/grad_mode.h>
#include <torch/types.h>

#include <functional>
#include <memory>
#include <optional>
#include <unordered_set>
#include <vector>
#include <utility>
#include <unordered_map>
#include <c10/core/impl/VirtualGuardImpl.h>

namespace torchfea
{
    class AssemblyRuntime;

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

    /// Groups device-slot replacements made while preparing one runtime tree.
    class RuntimeBuild final
    {
    public:
        /// Starts a build with empty dependency and rollback records.
        RuntimeBuild() = default;

        /// Keeps rollback records within their originating build.
        RuntimeBuild(const RuntimeBuild &) = delete;

        /// Keeps rollback records within their originating build.
        RuntimeBuild &operator=(const RuntimeBuild &) = delete;

        /// Restores replaced slots if preparation ended before commit.
        ~RuntimeBuild()
        {
            for (auto it = this->m_undo.rbegin(); it != this->m_undo.rend(); ++it)
            {
                (*it)();
            }
        }

        /// Checks whether this build has already prepared a shared dependency.
        ///
        /// @param[in] p_runtime Snapshot currently registered by its model.
        /// @return True for snapshots constructed during this build.
        bool contains(const std::shared_ptr<const Runtime> &p_runtime) const
        {
            return this->m_prepared.contains(p_runtime);
        }

        /// Links a newly prepared snapshot and records the previous slot for rollback.
        ///
        /// @param[in,out] p_slots Device slots of the owning model.
        /// @param[in] p_runtime Fresh calculation snapshot.
        template <class R>
        void link(std::unordered_map<torch::Device, std::shared_ptr<R>> &p_slots, std::shared_ptr<R> p_runtime)
        {
            const auto device = p_runtime->get_device();
            const auto found = p_slots.find(device);
            const auto previous = found == p_slots.end() ? nullptr : found->second;
            this->m_prepared.insert(p_runtime);
            this->m_undo.emplace_back([&p_slots, device, previous]
            {
                if (previous)
                {
                    p_slots.at(device) = previous;
                }
                else
                {
                    p_slots.erase(device);
                }
            });
            p_slots.insert_or_assign(device, std::move(p_runtime));
        }

        /// Accepts all links after the requested device trees have been prepared.
        void commit() noexcept
        {
            this->m_undo.clear();
            this->m_prepared.clear();
        }

    private:
        std::vector<std::function<void()>> m_undo; ///< Slot restorations in construction order.
        std::unordered_set<std::shared_ptr<const Runtime>> m_prepared; ///< Dependencies created in this build.
    };

    /// Shared protocol for editing a component and refreshing its runtime.
    class Component
    {
    public:
        /// Releases the component and its owned resources.
        virtual ~Component() = default;

        /// Releases every device snapshot owned by this model and its dependencies.
        virtual void clear_runtimes() = 0;

        /// Provides the current topology and referenced component names.
        ///
        /// @return Persistent topology and references.
        virtual const ComponentDefinition &get_definition() const = 0;

        /// Stores parameter inputs of the expected type for the next runtime update.
        ///
        /// @param[in] p_parameters Parameter record of the expected concrete type.
        virtual void set_parameters(const ComponentParameters &p_parameters) = 0;
    };

    /// Model component whose calculations resolve named assembly targets.
    /// @tparam R Runtime protocol shared with the parent assembly.
    template <class R>
    class AssemblyComponent : public Component
    {
    public:
        using RuntimeType = R;

        /// Builds this component for the supplied assembly device.
        ///
        /// @param[in] p_runtime Assembly geometry and numbering on the target device.
        /// @return Snapshot shared with the component's device slot.
        std::shared_ptr<R> build_runtimes(const AssemblyRuntime &p_runtime)
        {
            RuntimeBuild build;
            auto runtime = this->build_runtimes(p_runtime, build);
            build.commit();
            return runtime;
        }

        /// Refreshes geometry, named references and caches for this component.
        ///
        /// @param[in] p_runtime Current runtime resolving named targets.
        /// @param[in,out] p_build Current hierarchy preparation.
        /// @return Snapshot linked into the parent runtime.
        virtual std::shared_ptr<R> build_runtimes(const AssemblyRuntime &p_runtime, RuntimeBuild &p_build) = 0;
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

        /// Borrows the model's current runtime until the next build on this device.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Mutable slot for the specified device.
        virtual R &get_runtime(torch::Device p_device = torch::kCPU) final
        {
            return *this->m_runtimes.at(resolve_device(p_device));
        }

        /// Borrows a read-only runtime until the next build on this device.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Read-only slot for the specified device.
        virtual const R &get_runtime(torch::Device p_device = torch::kCPU) const final
        {
            return *this->m_runtimes.at(resolve_device(p_device));
        }

        /// Releases all snapshots registered by this model.
        void clear_runtimes() override
        {
            this->m_runtimes.clear();
        }

        /// Retains a device snapshot across subsequent rebuilds.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Shared read-only snapshot.
        std::shared_ptr<const R> get_shared_runtime(torch::Device p_device = torch::kCPU) const
        {
            return this->m_runtimes.at(resolve_device(p_device));
        }

    protected:
        /// Finds a dependency already constructed within this preparation.
        ///
        /// @param[in] p_device Concrete device being prepared.
        /// @param[in] p_build Current hierarchy preparation.
        /// @return Shared snapshot or an empty pointer on the first visit.
        std::shared_ptr<R> _built_runtime(torch::Device p_device, const RuntimeBuild &p_build) const
        {
            const auto found = this->m_runtimes.find(p_device);
            if (found != this->m_runtimes.end() && p_build.contains(found->second))
            {
                return found->second;
            }
            return {};
        }

        /// Records a completed runtime in the model's device map.
        ///
        /// @param[in,out] p_build Current hierarchy preparation.
        /// @param[in] p_runtime Fresh snapshot to share with the parent.
        /// @return The same snapshot stored by the model.
        std::shared_ptr<R> _link_runtime(RuntimeBuild &p_build, std::shared_ptr<R> p_runtime)
        {
            p_build.link(this->m_runtimes, p_runtime);
            return p_runtime;
        }

        /// Borrows model inputs while preparing runtime copies or derived caches.
        ///
        /// @return Read-only input record; numerical evaluations use prepared runtime values.
        const P &_get_parameters() const
        {
            return this->m_parameters;
        }

    private:
        const D m_definition;                                  ///< Persistent topology and references.
        P m_parameters;                                  ///< Tensor-only inputs with independent, graph-connected CPU storage.
        std::unordered_map<torch::Device, std::shared_ptr<R>> m_runtimes; ///< Calculation caches indexed by device.
    };

    /// Components that prepare their runtime from named assembly dependencies.
    /// @tparam D Persistent definition.
    /// @tparam P Tensor-only parameters.
    /// @tparam R Calculation runtime.
    /// @tparam B Assembly component category.
    template <class D, class P, class R, class B = AssemblyComponent<R>>
    class TypedAssemblyComponent : public TypedComponent<D, P, R, B>
    {
    public:
        using TypedComponent<D, P, R, B>::TypedComponent;

        using B::build_runtimes;

        /// Builds this model's runtime from its inputs and the parent's device-local geometry.
        ///
        /// @param[in] p_runtime Parent resolving target names and coordinate ranges.
        /// @param[in,out] p_build Current hierarchy preparation.
        /// @return Shared runtime registered by both model and parent.
        std::shared_ptr<typename B::RuntimeType> build_runtimes(const AssemblyRuntime &p_runtime,
                                                                RuntimeBuild &p_build) final
        {
            return this->_link_runtime(p_build, std::make_shared<R>(this->get_definition(),
                                                                    this->_get_parameters(), p_runtime));
        }
    };
} // namespace torchfea
