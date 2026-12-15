#pragma once

#include "component.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace torchfea
{
    class BaseSurface;
    class Surface;

    /// Continuous inputs accepted by the BaseSurface family.
    struct BaseSurfaceParameters : EmptyParameters
    {
        using Model = BaseSurface; ///< Model interface using these inputs.
    };

    /// Derived face-node topology extracted from the part's Abaqus surface selections.
    struct BaseSurfaceDefinition : TaggedDefinition
    {
        using Model = BaseSurface; ///< Model interface created by this definition.
        using Parent = Surface;    ///< Direct model owner.

        std::vector<std::vector<int64_t>> m_elems; ///< Extracted part-local face-node rows.

        /// Stores the extracted node rows in the original interpolation order.
        ///
        /// @param[in] p_elems Zero-based part-local connectivity, one equally sized row per face.
        explicit BaseSurfaceDefinition(std::vector<std::vector<int64_t>> p_elems) : m_elems(std::move(p_elems)) {}

        /// Registers a face type for connectivity grouping and archive loading before model construction.
        ///
        /// @tparam D Face definition with a stable name and a fixed number of nodes.
        /// @param[in] p_order Position in the evaluation order, lowest first.
        /// @return True on insertion, false for an empty name or a duplicate name, node count or position.
        template <class D> static bool register_type(const std::size_t p_order)
        {
            static_assert(D::m_num_nodes_per_elem > 0);
            if (D::m_type.empty())
            {
                return false;
            }
            auto &types = _registry();
            for (const auto &type : types)
            {
                if (type.m_name == D::m_type || type.m_node_count == D::m_num_nodes_per_elem || type.m_order == p_order)
                {
                    return false;
                }
            }
            /// @param[in] p_rows Part-local face rows in interpolation order.
            /// @return Definition owning the extracted connectivity.
            const auto create = [](std::vector<std::vector<int64_t>> p_rows)
            { return std::make_shared<D>(std::move(p_rows)); };
            types.push_back({D::m_type, D::m_num_nodes_per_elem, p_order, create});
            std::ranges::sort(types, {}, &Type::m_order);
            return true;
        }

        /// Creates the concrete surface selected by the dynamic type of this definition.
        ///
        /// @return Model selected by this definition in a heterogeneous collection.
        virtual std::shared_ptr<BaseSurface> create_component() const = 0;

        /// Writes the part-local connectivity in face order.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(archive::Writer &p_out) const final;

        /// Restores a group of faces with a common interpolation.
        /// @param[in,out] p_in Archive member positioned at the interpolation name.
        /// @return Registered face definition, or an empty pointer for an unknown type.
        static std::shared_ptr<const BaseSurfaceDefinition> deserialize(archive::Reader &p_in);

    private:
        /// One interpolation shared by the face grouping and archive readers.
        struct Type
        {
            using Factory =
                std::function<std::shared_ptr<const BaseSurfaceDefinition>(std::vector<std::vector<int64_t>>)>;

            std::string_view m_name;  ///< Persistent interpolation name.
            std::size_t m_node_count; ///< Number of local nodes per face.
            std::size_t m_order;      ///< Evaluation order across face types.
            Factory m_create;         ///< Face group factory.

            /// Reads part-local face rows for this interpolation.
            /// @param[in,out] p_in Archive member positioned after the interpolation name.
            /// @return Face definition with validated connectivity.
            std::shared_ptr<const BaseSurfaceDefinition> read_fields(archive::Reader &p_in) const;
        };
        using Registry = std::vector<Type>; ///< Interpolations sorted by evaluation order.

        /// @return Registered face types in evaluation order.
        static Registry &_registry();

        friend std::vector<std::shared_ptr<const BaseSurfaceDefinition>> create_surface_definitions(
            std::vector<std::vector<int64_t>> p_faces);
    };

    /// Original interpolation and quadrature for one T3, T6, Q4 or Q8 face type.
    struct SurfaceQuadrature
    {
        torch::Tensor m_shape;   ///< Shape values and natural derivatives [q,3,node], CPU float64.
        torch::Tensor m_weights; ///< Natural integration weights [q], CPU float64.
    };

    /// Common geometry of face interpolation types.
    class BaseSurface : public Component, public std::enable_shared_from_this<BaseSurface>
    {
    public:
        using Model = BaseSurface;                ///< Heterogeneous model interface.
        using Definition = BaseSurfaceDefinition; ///< Family topology.
        using Parameters = BaseSurfaceParameters; ///< Family inputs.

        /// Creates a device-local component without copying immutable inputs.
        /// @param[in] p_device Target device.
        /// @return Concrete component for the selected device.
        virtual std::shared_ptr<BaseSurface> shallow_copy(torch::Device p_device) const = 0;
        torch::Tensor m_connectivity; ///< Part-local node rows [face,node], int64.
        torch::Tensor m_nodes;        ///< Part-reference face nodes [face,node,xyz], float64 with graph.
        torch::Tensor m_shape;        ///< Shape values and natural derivatives [q,3,node].
        torch::Tensor m_weights;      ///< Natural integration weights [q].
        torch::Tensor m_jacobian;     ///< Reference surface maps [face,q,xyz,2].
        torch::Tensor m_det_jacobian; ///< Reference surface area factors [face,q].
        torch::Tensor m_points;       ///< Reference integration points [face,q,xyz].
        torch::Tensor m_normals;      ///< Reference oriented area normals [face,q,xyz].
        torch::Tensor m_indices;      ///< Part-local displacement indices [face,node,xyz], int64.
        /// Sets the inputs used by the next preparation.
        ///
        /// @param[in] p_parameters Independent working inputs of the concrete type.
        virtual void set_parameters(const ComponentParameters &p_parameters) = 0;

        /// Computes surface integration data from the same faces used during numbering.
        void prepare() override;

        /// Allows destruction through the BaseSurface interface.
        virtual ~BaseSurface() = default;

        /// Locates the owning named surface without extending its lifetime.
        ///
        /// @return Weak parent reference, empty before binding or expired after the owner is released.
        std::weak_ptr<const Surface> get_parent() const noexcept { return this->m_parent; }

        /// Borrows the persistent definition of this face connectivity without copying working parameters.
        ///
        /// @return Immutable definition retained by this model.
        virtual const BaseSurfaceDefinition &get_definition() const override = 0;

        /// @return Local triangle indices in the original mesh export order.
        virtual std::span<const std::array<int, 3>> get_triangles() const noexcept = 0;

        /// Provides this surface type's original shape functions and integration rule.
        ///
        /// @return Shared read-only CPU float64 shape data and natural weights.
        virtual const SurfaceQuadrature &quadrature() const = 0;

    protected:
        /// Shallow-copies the surface interpolation data and prepared tensors.
        /// @param[in,out] p_copy New face group retaining the concrete surface definition.
        /// @param[in] p_device Device of the target part.
        void shallow_copy(BaseSurface &p_copy, torch::Device p_device) const;

        /// Evaluates the original surface shape values and derivatives at fixed natural integration points.
        ///
        /// @tparam p_node_count Fixed nodes per face.
        /// @tparam p_coefficient_count Number of row-major polynomial coefficients.
        /// @tparam p_coordinate_count Number of flattened natural point coordinates, divisible by two.
        /// @param[in] p_coefficients Row-major original shape polynomial coefficients [node,term].
        /// @param[in] p_points Row-major natural integration coordinates [q,2].
        /// @return Fixed shape values and two natural derivatives in row-major [q,3,node] order.
        template <std::size_t p_node_count, std::size_t p_coefficient_count, std::size_t p_coordinate_count>
        static constexpr std::array<double, p_coordinate_count / 2 * 3 * p_node_count> make_shape(
            const std::array<double, p_coefficient_count> &p_coefficients,
            const std::array<double, p_coordinate_count> &p_points)
        {
            static_assert(p_node_count > 0);
            static_assert(p_coefficient_count > 0 && p_coefficient_count % p_node_count == 0);
            static_assert(p_coordinate_count % 2 == 0);
            /// Fixed number of polynomial terms per node.
            constexpr std::size_t term_count = p_coefficient_count / p_node_count;
            static_assert(term_count <= 8);
            std::array<double, p_coordinate_count / 2 * 3 * p_node_count> shape{};
            for (std::size_t point_index = 0; point_index < p_coordinate_count / 2; ++point_index)
            {
                const double g = p_points[point_index * 2];
                const double h = p_points[point_index * 2 + 1];
                /// Original polynomial basis followed by its g and h derivatives.
                const std::array<std::array<double, 8>, 3> basis{{{1., g, h, g * h, g * g, h * h, g * g * h, g * h * h},
                                                                  {0., 1., 0., h, 2. * g, 0., 2. * g * h, h * h},
                                                                  {0., 0., 1., g, 0., 2. * h, g * g, 2. * g * h}}};
                for (std::size_t row = 0; row < 3; ++row)
                {
                    for (std::size_t node = 0; node < p_node_count; ++node)
                    {
                        double value = 0.;
                        for (std::size_t term = 0; term < term_count; ++term)
                        {
                            value += p_coefficients[node * term_count + term] * basis[row][term];
                        }
                        shape[(point_index * 3 + row) * p_node_count + node] = value;
                    }
                }
            }
            return shape;
        }

        /// Copies a precomputed shape table and weights into tensor storage.
        ///
        /// @param[in] p_shape Row-major fixed shape values and natural derivatives [q,3,node].
        /// @param[in] p_node_count Fixed nodes per face of this type.
        /// @param[in] p_weights Natural integration weights [q].
        /// @return Independently stored CPU float64 shape values, derivatives and weights.
        static SurfaceQuadrature make_rule(std::span<const double> p_shape, int64_t p_node_count,
                                           std::span<const double> p_weights);

    private:
        std::weak_ptr<const Surface> m_parent; ///< Direct model owner.

        /// Records a weak link to the owning named surface after the model tree is complete.
        ///
        /// @param[in] p_parent Direct owner in the completed model tree.
        virtual void bind_parent(std::weak_ptr<const Surface> p_parent) { this->m_parent = std::move(p_parent); }

        friend class Surface;
    };
} // namespace torchfea
