#pragma once

#include "part/elements/dimension3/element_3d.h"

#include <array>
#include <cstdint>
#include <span>
#include <typeinfo>

namespace torchfea
{
    class C3D20;

    /// Continuous inputs of C3D20, currently empty.
    struct C3D20Parameters final : Element3DParameters
    {
        using Model = C3D20; ///< Model accepting these inputs.

        /// Creates an empty record for a parameter copy.
        ///
        /// @return Independent component parameters.
        C3D20Parameters clone() const { return *this; }

        /// Creates an empty record for model initialization.
        ///
        /// @return Independent initial parameters.
        C3D20Parameters detached() const { return *this; }
    };

    /// Connectivity and material inputs for a C3D20 solid block.
    struct C3D20Definition final : Element3DDefinition, std::enable_shared_from_this<C3D20Definition>
    {
        using Model = C3D20; ///< Model created by this definition.

        static constexpr std::string_view m_type = "C3D20"; ///< Stable archive type name.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        C3D20Parameters m_parameters; ///< Initial C3D20 inputs.

        using Element3DDefinition::Element3DDefinition;

        /// @return Local corner pairs in Abaqus C3D20 midside-node order.
        MidsideNodes get_midside_nodes() const override
        {
            static constexpr std::pair<int64_t, int64_t> edges[]{{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6},
                                                                 {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
            return {8, edges};
        }

        /// @return Independent C3D20Definition snapshot.
        std::shared_ptr<const ElementDefinition> clone() const override
        {
            auto copy = std::make_shared<C3D20Definition>(*this);
            copy->_clone_contributions();
            return copy;
        }

    private:
        /// @return Model sharing this frozen snapshot.
        std::shared_ptr<BaseElement> _create_component() const override;
    };

    /// Isoparametric 20-node solid with the TorchFEA reference quadrature.
    class C3D20 final : public Element3D
    {
    public:
        using Model = C3D20;                ///< Concrete model.
        using Definition = C3D20Definition; ///< Persistent inputs.
        using Parameters = C3D20Parameters; ///< Component inputs.

        /// Shares immutable model inputs and transfers prepared tensors to the selected device.
        /// @param[in] p_device Target calculation device.
        /// @return Local component with independent writable state.
        std::shared_ptr<BaseElement> shallow_copy(torch::Device p_device) const override;

        static constexpr int64_t m_num_nodes_per_elem = 20; ///< Fixed nodes per solid element.
        static constexpr int64_t m_num_gaussian = 27;       ///< Fixed natural integration points.
        static constexpr int64_t m_num_surfaces = 6;        ///< Fixed number of Abaqus element faces.

        /// Element-local node indices on each face in Abaqus order.
        static const std::array<std::span<const int64_t>, m_num_surfaces> m_surface_nodes;

        /// Reads this block's element labels, connectivity and assigned material definition.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definition; }

        /// Returns the empty parameter record used by this C3D20 solid block.
        ///
        /// @return A separate parameter record with no continuous fields.
        Parameters get_parameters() const { return {}; }

        /// Provides this solid type's original Abaqus face node ordering.
        ///
        /// @return Read-only local face-node views with static storage, including any midside nodes.
        std::span<const std::span<const int64_t>> get_surface_nodes() const override { return m_surface_nodes; }

        /// Provides the natural-coordinate integration rule for this solid type.
        ///
        /// @return Read-only natural shape derivatives [q,node,3] and weights [q].
        const SolidQuadrature &quadrature() const override;

    private:
        std::shared_ptr<const C3D20Definition> m_definition; ///< Retained topology.

        /// Creates an empty destination for shallow_copy().
        C3D20() = default;

        /// Retains the C3D20 solid block definition.
        ///
        /// @param[in] p_definition Topology and initial inputs retained by this model.
        explicit C3D20(std::shared_ptr<const C3D20Definition> p_definition)
            : Element3D(*p_definition, m_num_nodes_per_elem), m_definition(std::move(p_definition))
        {
        }

        friend struct C3D20Definition;
    };
} // namespace torchfea
