#pragma once

#include "component.h"
#include "energy_provider.h"
#include "part/elements/materials/base.h"

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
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
    struct ElementDefinition : TaggedDefinition
    {
        using Model = BaseElement; ///< Model interface created by this definition.
        using Parent = Part;       ///< Direct model owner.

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
        template <class D>
            requires std::is_base_of_v<MaterialDefinition, D>
        std::string add_material(D p_definition, std::string p_name = {},
                                 std::optional<std::vector<int64_t>> p_element_indices = std::nullopt)
        {
            return this->add_material(
                std::shared_ptr<const MaterialDefinition>(std::make_shared<D>(std::move(p_definition))),
                std::move(p_name), std::move(p_element_indices));
        }

        /// Attaches a shared material read from a model or supplied through the C API.
        /// @param[in] p_definition Immutable law.
        /// @param[in] p_name Optional unique name.
        /// @param[in] p_element_indices Optional block-local rows.
        /// @return Assigned material name.
        std::string add_material(std::shared_ptr<const MaterialDefinition> p_definition, std::string p_name = {},
                                 std::optional<std::vector<int64_t>> p_element_indices = std::nullopt);

        /// Local edge endpoints follow the order of the appended midside nodes.
        struct MidsideNodes
        {
            size_t m_corners = 0;                                 ///< Number of corner nodes at the start of each row.
            std::span<const std::pair<int64_t, int64_t>> m_edges; ///< Pairs of local corner indices.
        };

        /// @return Edge layout for an existing quadratic element, empty for other interpolations.
        virtual MidsideNodes get_midside_nodes() const { return {}; }

        /// @return Empty higher-order block with the same assignments, or null for unchanged blocks.
        virtual std::shared_ptr<ElementDefinition> create_quadratic() const { return {}; }

        /// Creates the concrete element selected by the dynamic type of this definition.
        ///
        /// @return Model selected by this definition in a heterogeneous collection.
        std::shared_ptr<BaseElement> create_component() const { return this->clone()->_create_component(); }

        /// @return Independent snapshot of the concrete definition and all child inputs.
        virtual std::shared_ptr<const ElementDefinition> clone() const = 0;

        /// Registers one concrete element definition before model archives are read.
        /// @tparam D Concrete definition providing a stable type name and field reader.
        /// @return True for a new type name. Existing readers remain unchanged.
        template <class D> static bool register_type()
        {
            /// @param[in,out] p_in Archive member positioned at the element fields.
            /// @return Concrete block with its child definitions restored.
            const auto read_fields = [](archive::Reader &p_in) -> std::shared_ptr<const ElementDefinition>
            {
                auto block = std::make_shared<D>(std::vector<std::vector<int64_t>>{});
                return block->read_fields(p_in) ? block : nullptr;
            };
            return !D::m_type.empty() && _registry().emplace(D::m_type, read_fields).second;
        }

        /// Reads the type name and the corresponding definition fields.
        /// @param[in,out] p_in Archive member positioned at the type name.
        /// @return Concrete definition, or an empty pointer for an unknown type.
        static std::shared_ptr<const ElementDefinition> deserialize(archive::Reader &p_in);

    private:
        /// @return Component sharing this already frozen definition.
        virtual std::shared_ptr<BaseElement> _create_component() const = 0;

        friend class Part;

        using Registry = std::map<std::string, std::function<std::shared_ptr<const ElementDefinition>(
                                                   archive::Reader &)>>; ///< Registered element readers.

        /// @return Readers owned by the element family.
        static Registry &_registry();

        std::map<std::string, std::shared_ptr<const MaterialDefinition>> m_materials_def; ///< Named constitutive laws.
        std::map<std::string, std::vector<int64_t>>
            m_material_element_indices; ///< Optional sorted local rows for each restricted material.

        friend struct Element3DDefinition;
    };

    /// Standard C++ coordinate numbering shared by the model and its placements.
    struct ElementDofs
    {
        std::vector<int64_t> m_indices;   ///< Flat indices in connectivity order.
        std::array<int64_t, 3> m_shape{}; ///< Element count, nodes per element and coordinates per node.
    };

    /// Dimension-independent model inputs, topology queries and geometry preparation.
    class BaseElement : public Component, public EnergyProvider, public std::enable_shared_from_this<BaseElement>
    {
    public:
        using Model = BaseElement;            ///< Heterogeneous model interface.
        using Definition = ElementDefinition; ///< Family topology.
        using Parameters = ElementParameters; ///< Family inputs.

        /// Creates a device-local component without copying immutable inputs.
        /// @param[in] p_device Target device.
        /// @return Concrete component for the selected device.
        virtual std::shared_ptr<BaseElement> shallow_copy(torch::Device p_device) const = 0;

        /// Materializes the model's numbering for CPU evaluation or a tensor query.
        /// @param[in] p_dofs Local, full or reduced element numbering.
        /// @return Independent int64 tensor in element, node and coordinate order.
        static torch::Tensor index_tensor(const ElementDofs &p_dofs)
        {
            return torch::tensor(p_dofs.m_indices, torch::kLong).reshape(p_dofs.m_shape);
        }

        /// Counts the elements in this block.
        ///
        /// @return Number of element connectivity rows.
        virtual int64_t get_num_elements() const = 0;

        /// Counts the nodes used by each element in this block.
        ///
        /// @return Fixed interpolation node count of this block.
        virtual int64_t get_num_nodes_per_element() const = 0;

        /// Releases an element through its polymorphic interface.
        virtual ~BaseElement();

        /// Locates the owning part without extending its lifetime.
        ///
        /// @return Weak parent reference, empty before binding or expired after the owner is released.
        std::weak_ptr<const Part> get_parent() const noexcept { return this->m_parent; }

        /// Provides the topology and material assigned to this element block.
        ///
        /// @return Read-only block definition borrowed for the lifetime of the component.
        virtual const ElementDefinition &get_definition() const override = 0;

        /// Provides the local boundary-node ordering of a concrete element type.
        ///
        /// @return Read-only boundary node rows in Abaqus order, borrowed from static type data.
        virtual std::span<const std::span<const int64_t>> get_surface_nodes() const = 0;

        /// @return Read-only local numbering in element connectivity order.
        const ElementDofs &get_local_rgc_indices() const { return *this->m_local_rgc_indices; }

    protected:
        std::shared_ptr<const ElementDofs> m_local_rgc_indices; ///< Part-local numbering shared by all placements.

        /// Records a weak link to the owning part after the model tree is complete.
        ///
        /// @param[in] p_parent Direct owner in the completed model tree.
        virtual void bind_parent(std::weak_ptr<const Part> p_parent) { this->m_parent = std::move(p_parent); }

    private:
        std::weak_ptr<const Part> m_parent; ///< Direct model owner.

        friend class Part;
    };
} // namespace torchfea
