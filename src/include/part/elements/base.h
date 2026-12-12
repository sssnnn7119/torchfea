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

        std::vector<int64_t> m_element_labels;  ///< Part-local labels matching connectivity row order.
        std::vector<std::vector<int64_t>>
            m_elems;  ///< Local connectivity; row width matches the element type.
        std::shared_ptr<const MaterialDefinition>
            m_material_def; ///< Assigned law, empty for material-free elements.

        /// Defines an element block by its local connectivity and assigned material.
        ///
        /// @param[in] p_element_labels Part-local element labels, one per connectivity row.
        /// @param[in] p_elems Zero-based local node indices, one equally sized row per element.
        /// @param[in] p_material Optional constitutive definition owned by this block.
        ElementDefinition(std::vector<int64_t> p_element_labels, std::vector<std::vector<int64_t>> p_elems,
                          std::shared_ptr<const MaterialDefinition> p_material)
            : m_element_labels(std::move(p_element_labels)), m_elems(std::move(p_elems)),
              m_material_def(std::move(p_material))
        {
        }

        /// Creates the concrete element selected by the dynamic type of this definition.
        ///
        /// @return Model selected by this definition in a heterogeneous collection.
        virtual std::shared_ptr<BaseElement> create_component() const = 0;
    };

    /// Dimension-independent calculations of one prepared element block.
    class BaseElementRuntime : public EnergyProvider
    {
    public:
        using Model = BaseElement; ///< Model interface preparing this runtime.

        /// Prepares geometry-dependent data after numbering. Blocks without geometry need no work here.
        ///
        /// @param[in] p_nodes Complete reference nodes on the calculation device.
        virtual void prepare_geometry(const torch::Tensor &p_nodes) {}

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

        /// Records a weak link to the owning part after the model tree is complete.
        ///
        /// @param[in] p_parent Direct owner in the completed model tree.
        virtual void bind_parent(std::weak_ptr<const Part> p_parent)
        {
            this->m_parent = std::move(p_parent);
        }

        /// Borrows the prepared calculations for runtime ownership transfer or updates.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Runtime borrowed until the next build on this device or model destruction; prepare it before numerical evaluation.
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

        /// Registers the block topology needed to activate coordinates before integration.
        ///
        /// @param[in] p_nodes Complete reference nodes on the calculation device.
        /// @param[in] p_offset First coordinate of the owner.
        /// @return Shared block runtime awaiting geometry preparation.
        virtual std::shared_ptr<BaseElementRuntime> create_runtime(const torch::Tensor &p_nodes,
                                                                  int64_t p_offset) = 0;

        /// Builds a complete standalone element snapshot, including its integration data.
        ///
        /// @param[in] p_nodes Device-local reference coordinates.
        /// @param[in] p_offset First coordinate of this block's owner.
        /// @return Shared element calculation.
        std::shared_ptr<const BaseElementRuntime> build_runtimes(const torch::Tensor &p_nodes, int64_t p_offset);

    private:
        std::weak_ptr<const Part> m_parent; ///< Direct model owner.
    };

}  // namespace torchfea
