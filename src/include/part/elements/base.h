#pragma once

#include "energy_provider.h"
#include "part/elements/materials/base.h"

#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace torchfea
{

    /// Continuous inputs accepted by the BaseElement family.
    struct ElementParameters : EmptyParameters
    {
        using Model = BaseElement; ///< Model interface using these inputs.
    };

    /// Dimension-independent element topology and its assigned material.
    struct ElementDefinition : ComponentDefinition
    {
        using Model = BaseElement; ///< Model interface created by this definition.
        using Parent = Part; ///< Direct model owner.

        std::vector<std::vector<int64_t>> m_elems; ///< Local node connectivity in element row order.

        /// @return Constitutive laws by name.
        const auto &get_materials() const noexcept { return this->m_materials_def; }

        /// @return Local rows by material name. An absent entry covers the whole block.
        const auto &get_material_element_indices() const noexcept { return this->m_material_element_indices; }

        /// Defines a block with an optional initial full-block material.
        /// @param[in] p_elems Zero-based local node indices, one row per element.
        /// @param[in] p_material Initial constitutive law, if already available.
        explicit ElementDefinition(std::vector<std::vector<int64_t>> p_elems,
                                   std::shared_ptr<const MaterialDefinition> p_material = {})
            : m_elems(std::move(p_elems))
        {
            if (p_material)
            {
                this->m_materials_def.emplace("material_0", std::move(p_material));
            }
        }

        /// Adds a constitutive law to this block. Contributions on overlapping rows are summed.
        /// @param[in] p_definition Concrete material definition.
        /// @param[in] p_name Optional unique name.
        /// @param[in] p_element_indices Zero-based rows, omitted for the whole block.
        /// @return Assigned material name.
        template<class D> requires std::is_base_of_v<MaterialDefinition, D>
        std::string add_material(D p_definition, std::string p_name = {},
                                 std::optional<std::vector<int64_t>> p_element_indices = std::nullopt)
        {
            return this->add_material(std::shared_ptr<const MaterialDefinition>(
                std::make_shared<D>(std::move(p_definition))), std::move(p_name), std::move(p_element_indices));
        }

        /// Attaches a shared material read from a model or supplied through the C API.
        /// @param[in] p_definition Immutable law.
        /// @param[in] p_name Optional unique name.
        /// @param[in] p_element_indices Optional block-local rows.
        /// @return Assigned material name.
        std::string add_material(std::shared_ptr<const MaterialDefinition> p_definition, std::string p_name = {},
                                 std::optional<std::vector<int64_t>> p_element_indices = std::nullopt);

        /// Creates the concrete element selected by the dynamic type of this definition.
        ///
        /// @return Model selected by this definition in a heterogeneous collection.
        virtual std::shared_ptr<BaseElement> create_component() const = 0;

    private:
        std::map<std::string, std::shared_ptr<const MaterialDefinition>>
            m_materials_def; ///< Named constitutive laws.
        std::map<std::string, std::vector<int64_t>>
            m_material_element_indices; ///< Optional sorted local rows for each restricted material.

        friend class Part;
    };

    /// Dimension-independent calculations of one prepared element block.
    class BaseElementRuntime : public EnergyProvider
    {
    public:
        using Model = BaseElement; ///< Model interface preparing this runtime.

        /// Counts the elements represented by this runtime.
        ///
        /// @return Number of element connectivity rows.
        virtual int64_t get_num_elements() const = 0;

        /// Counts the nodes used by each element in this block.
        ///
        /// @return Fixed interpolation node count of this block.
        virtual int64_t get_num_nodes_per_element() const = 0;
    };

    /// Dimension-independent model inputs, topology queries and runtime preparation.
    class BaseElement : public Component, public std::enable_shared_from_this<BaseElement>
    {
    public:
        using Model = BaseElement; ///< Heterogeneous model interface.
        using Definition = ElementDefinition; ///< Family topology.
        using Parameters = ElementParameters; ///< Family inputs.
        using Runtime = BaseElementRuntime; ///< Family runtime.

        /// Releases an element through its polymorphic interface.
        virtual ~BaseElement();

        /// Locates the owning part without extending its lifetime.
        ///
        /// @return Weak parent reference, empty before binding or expired after the owner is released.
        std::weak_ptr<const Part> get_parent() const noexcept { return this->m_parent; }

        /// Borrows the prepared calculations for runtime ownership transfer or updates.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Runtime borrowed until the next build on this device or model destruction.
        virtual BaseElementRuntime &get_runtime(torch::Device p_device = torch::kCPU) override = 0;

        /// Borrows the prepared calculations without accessing model inputs.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Read-only runtime borrowed until the next build on this device or model destruction.
        virtual const BaseElementRuntime &get_runtime(torch::Device p_device = torch::kCPU) const override = 0;

        /// Provides the topology and material assigned to this element block.
        ///
        /// @return Read-only block definition borrowed for the lifetime of the component.
        virtual const ElementDefinition &get_definition() const override = 0;

        /// Provides the local boundary-node ordering of a concrete element type.
        ///
        /// @return Read-only boundary node rows in Abaqus order, borrowed from static type data.
        virtual std::span<const std::span<const int64_t>> get_surface_nodes() const = 0;

    protected:
        /// Records a weak link to the owning part after the model tree is complete.
        ///
        /// @param[in] p_parent Direct owner in the completed model tree.
        virtual void bind_parent(std::weak_ptr<const Part> p_parent)
        {
            this->m_parent = std::move(p_parent);
        }

    private:
        std::weak_ptr<const Part> m_parent; ///< Direct model owner.

        /// Registers the block topology needed to activate coordinates before integration.
        ///
        /// @param[in] p_nodes Complete reference nodes on the calculation device.
        /// @return Shared block runtime awaiting geometry preparation.
        virtual std::shared_ptr<BaseElementRuntime> create_runtime(const torch::Tensor &p_nodes) = 0;

        friend class Part;
    };
}  // namespace torchfea
