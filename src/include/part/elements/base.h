#pragma once

#include "energy_provider.h"

#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace torchfea
{
    class MaterialsBase;
    class MaterialsBaseRuntime;

    /// Dimension-independent calculations of one prepared element block.
    class BaseElementRuntime : public EnergyProvider
    {
    public:
        /// Counts the elements represented by this runtime.
        ///
        /// @return Number of element connectivity rows.
        virtual int64_t get_num_elements() const = 0;

        /// Counts the nodes used by each element in this block.
        ///
        /// @return Fixed interpolation node count of this block.
        virtual int64_t get_num_nodes_per_element() const = 0;
    };

    /// Dimension-independent element topology and its assigned material.
    struct ElementDefinition final : ComponentDefinition
    {
        /// Defines an element block by its local connectivity and assigned material.
        ///
        /// @param[in] p_element_labels Part-local element labels, one per connectivity row.
        /// @param[in] p_elems Zero-based local node indices, one equally sized row per element.
        /// @param[in] p_material Constitutive model owned by this block.
        ElementDefinition(std::vector<int64_t> p_element_labels, std::vector<std::vector<int64_t>> p_elems,
                          std::shared_ptr<MaterialsBase> p_material)
            : m_element_labels(std::move(p_element_labels)), m_elems(std::move(p_elems)),
              m_material(std::move(p_material))
        {
        }
        std::vector<int64_t> m_element_labels;  ///< Part-local labels matching connectivity row order.
        std::vector<std::vector<int64_t>>
            m_elems;  ///< Local connectivity; row width matches the element type.
        std::shared_ptr<MaterialsBase> m_material;  ///< Material assigned to these elements.
    };

    /// Dimension-independent model inputs, topology queries and runtime preparation.
    class BaseElement : public Component
    {
    public:
        /// Releases an element through its polymorphic interface.
        ~BaseElement() override;

        /// Borrows the prepared calculations for runtime ownership transfer or updates.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Runtime borrowed until model destruction; prepare it before numerical evaluation.
        virtual BaseElementRuntime &get_runtime(torch::Device p_device = torch::kCPU) = 0;

        /// Borrows the prepared calculations without accessing model inputs.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Read-only runtime borrowed until model destruction.
        virtual const BaseElementRuntime &get_runtime(torch::Device p_device = torch::kCPU) const = 0;

        /// Provides the topology and material assigned to this element block.
        ///
        /// @return Read-only block definition borrowed until replacement or component destruction.
        const ElementDefinition &get_definition() const override = 0;

        /// Provides the local boundary-node ordering of a concrete element type.
        ///
        /// @return Read-only boundary node rows in Abaqus order, borrowed from static type data.
        virtual std::span<const std::span<const int64_t>> get_surface_nodes() const = 0;

        /// Constructs this block's concrete runtime for a part.
        ///
        /// @param[in] p_nodes Part-local reference coordinates [node,3] on the calculation device.
        /// @param[in,out] p_material Shared slot for the assigned material during this part construction.
        /// @return Newly constructed calculations for this block.
        virtual std::shared_ptr<const BaseElementRuntime>
        create_runtime(const torch::Tensor &p_nodes, std::shared_ptr<const MaterialsBaseRuntime> &p_material) const = 0;

        /// Refreshes type-specific geometry, integration data and degree-of-freedom maps.
        ///
        /// @param[in] p_nodes Reference node coordinates in the representation required by the element type.
        /// @param[in] p_offset Start of this instance in the full displacement vector.
        virtual void build_runtimes(const torch::Tensor &p_nodes, int64_t p_offset) = 0;
    };
}  // namespace torchfea
