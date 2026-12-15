#pragma once

#include "part/surface/base_surface.h"

#include <array>
#include <cstdint>
#include <span>
#include <string_view>
#include <typeinfo>

namespace torchfea
{
    class Q4;

    /// Continuous inputs of Q4, currently empty.
    struct Q4Parameters final : BaseSurfaceParameters
    {
        using Model = Q4; ///< Model accepting these inputs.

        /// Creates an empty record for a working parameter copy.
        ///
        /// @return Independent working parameters.
        Q4Parameters clone() const { return *this; }

        /// Creates an empty record for model initialization.
        ///
        /// @return Independent initial parameters.
        Q4Parameters detached() const { return *this; }
    };

    /// Part-local face connectivity for Q4.
    struct Q4Definition final : BaseSurfaceDefinition, std::enable_shared_from_this<Q4Definition>
    {
        using Model = Q4; ///< Model created by this definition.

        static constexpr std::string_view m_type = "Q4"; ///< Stable archive type name.
        Q4Parameters m_parameters;                       ///< Initial Q4 inputs.

        static constexpr int64_t m_num_nodes_per_elem = 4; ///< Fixed nodes per surface element.

        using BaseSurfaceDefinition::BaseSurfaceDefinition;

        /// @return Registered interpolation name.
        std::string_view get_type() const noexcept override { return m_type; }

        /// Creates the Q4 face group model from the definition.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<BaseSurface> create_component() const override;
    };

    /// Original 4-node surface interpolation and natural integration rule.
    class Q4 final : public BaseSurface
    {
    public:
        using Model = Q4;                ///< Concrete model.
        using Definition = Q4Definition; ///< Persistent inputs.
        using Parameters = Q4Parameters; ///< Working inputs.

        /// Shares immutable model inputs and transfers prepared tensors to the selected device.
        /// @param[in] p_device Target calculation device.
        /// @return Local component with independent writable state.
        std::shared_ptr<BaseSurface> shallow_copy(torch::Device p_device) const override;

        static constexpr int64_t m_num_nodes_per_elem =
            Definition::m_num_nodes_per_elem;        ///< Fixed nodes per surface element.
        static constexpr int64_t m_num_gaussian = 4; ///< Fixed natural integration points.

        /// Reads the face connectivity in part-local node order.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definition; }

        /// @return Local triangles in the original Q4 winding and export order.
        std::span<const std::array<int, 3>> get_triangles() const noexcept override
        {
            static constexpr std::array<int, 3> triangles[]{{0, 1, 2}, {0, 2, 3}};
            return triangles;
        }

        /// Returns the empty parameter record used by this Q4 face group.
        ///
        /// @return A separate parameter record with no continuous fields.
        Parameters get_parameters() const { return {}; }

        /// Accepts the empty input record for this Q4 face group without changing its topology.
        ///
        /// @param[in] p_parameters Empty parameter record for this component type.
        /// @throws c10::Error If the record does not match this model's Parameters type.
        void set_parameters(const ComponentParameters &p_parameters) override
        {
            TORCH_CHECK(typeid(p_parameters) == typeid(Parameters), "Expected Q4Parameters.");
        }

        /// Provides this surface type's original shape values, derivatives and integration weights.
        ///
        /// @return Shared read-only CPU float64 shape data and natural weights.
        const SurfaceQuadrature &quadrature() const override;

    private:
        std::shared_ptr<const Q4Definition> m_definition; ///< Retained topology.

        /// Creates an empty destination for shallow_copy().
        Q4() = default;

        /// Retains the Q4 face group definition.
        ///
        /// @param[in] p_definition Topology and initial inputs retained by this model.
        explicit Q4(std::shared_ptr<const Q4Definition> p_definition) : m_definition(std::move(p_definition)) {}

        friend struct Q4Definition;
    };
} // namespace torchfea
