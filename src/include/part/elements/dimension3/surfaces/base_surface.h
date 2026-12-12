#pragma once

#include "component.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace torchfea
{
    class BaseSurface;

    /// Continuous inputs accepted by the BaseSurface family.
    struct SurfaceParameters : EmptyParameters
    {
        using Model = BaseSurface; ///< Model interface using these inputs.
    };

    /// Derived face-node topology extracted from the part's Abaqus surface selections.
    struct SurfaceDefinition : ComponentDefinition
    {
        using Model = BaseSurface; ///< Model interface created by this definition.
        using Parent = Part; ///< Direct model owner.

        std::vector<std::vector<int64_t>> m_elems;  ///< Extracted part-local face-node rows.

        /// Stores the extracted node rows in the original interpolation order.
        ///
        /// @param[in] p_elems Zero-based part-local connectivity, one equally sized row per face.
        explicit SurfaceDefinition(std::vector<std::vector<int64_t>> p_elems) : m_elems(std::move(p_elems))
        {
        }

        /// Creates the concrete surface selected by the dynamic type of this definition.
        ///
        /// @return Model selected by this definition in a heterogeneous collection.
        virtual std::shared_ptr<BaseSurface> create_component() const = 0;
    };

    /// Original interpolation and quadrature for one T3, T6, Q4 or Q8 face type.
    struct SurfaceQuadrature
    {
        torch::Tensor m_shape;    ///< Shape values and natural derivatives [q,3,node], CPU float64.
        torch::Tensor m_weights;  ///< Natural integration weights [q], CPU float64.
    };

    /// Standalone reference integration geometry shared by consumers of one part surface block.
    class SurfaceRuntime : public Runtime
    {
    public:
        using Model = BaseSurface; ///< Model interface preparing this runtime.

        std::vector<std::vector<int64_t>> m_elems;  ///< Independent original part-local face topology.
        torch::Tensor m_connectivity;               ///< Part-local node rows [face,node], int64.
        torch::Tensor m_nodes;            ///< Part-reference face nodes [face,node,xyz], float64 with graph.
        torch::Tensor m_shape;            ///< Shape values and natural derivatives [q,3,node].
        torch::Tensor m_weights;          ///< Natural integration weights [q].
        torch::Tensor m_jacobian;         ///< Reference surface maps [face,q,xyz,2].
        torch::Tensor m_det_jacobian;     ///< Reference surface area factors [face,q].
        torch::Tensor m_points;           ///< Reference integration points [face,q,xyz].
        torch::Tensor m_normals;          ///< Reference oriented area normals [face,q,xyz].
        torch::Tensor m_indices;          ///< Part-local displacement indices [face,node,xyz], int64.

        /// Saves the local face topology for surface activation before integration.
        ///
        /// @param[in] p_definition Part-local face rows.
        /// @param[in] p_device Calculation device.
        /// @param[in] p_quadrature Fixed shape values, natural derivatives and integration weights.
        SurfaceRuntime(const SurfaceDefinition &p_definition, torch::Device p_device,
                       const SurfaceQuadrature &p_quadrature);

        /// Computes surface integration data from the same faces used during numbering.
        ///
        /// @param[in] p_nodes Part-reference coordinates retaining their geometry graph.
        void prepare_geometry(const torch::Tensor &p_nodes);
    };

    /// Base of the original T3, T6, Q4 and Q8 surface interpolation types.
    class BaseSurface : public Component, public std::enable_shared_from_this<BaseSurface>
    {
    public:
        using Model = BaseSurface; ///< Heterogeneous model interface.
        using Definition = SurfaceDefinition; ///< Family topology.
        using Parameters = SurfaceParameters; ///< Family inputs.
        using Runtime = SurfaceRuntime; ///< Family runtime.

        /// Allows destruction through the BaseSurface interface.
        virtual ~BaseSurface() = default;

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

        /// Borrows the persistent definition of this face connectivity without copying working parameters.
        ///
        /// @return Immutable definition retained by this model.
        virtual const SurfaceDefinition &get_definition() const override = 0;

        /// Accesses the existing face connectivity runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable snapshot borrowed until the next build on this device.
        /// @throws std::out_of_range If this device has no prepared runtime.
        virtual SurfaceRuntime &get_runtime(torch::Device p_device = torch::kCPU) override = 0;

        /// Accesses the existing face connectivity runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only snapshot borrowed until the next build on this device.
        /// @throws std::out_of_range If this device has no prepared runtime.
        virtual const SurfaceRuntime &get_runtime(torch::Device p_device = torch::kCPU) const override = 0;

        /// Keeps this device's face connectivity runtime alive across later rebuilds.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Shared geometry retained across subsequent builds.
        /// @throws std::out_of_range If this device has no prepared runtime.
        virtual std::shared_ptr<const SurfaceRuntime> get_shared_runtime(torch::Device p_device = torch::kCPU) const = 0;

        /// Provides this surface type's original shape functions and integration rule.
        ///
        /// @return Shared read-only CPU float64 shape data and natural weights.
        virtual const SurfaceQuadrature &quadrature() const = 0;

        /// Registers the face topology before resolving surface loads.
        ///
        /// @param[in] p_device Calculation device.
        /// @return Shared face runtime awaiting geometry preparation.
        virtual std::shared_ptr<SurfaceRuntime> create_runtime(torch::Device p_device) = 0;

        /// Refreshes this block's reference geometry in part-local coordinates.
        ///
        /// @param[in] p_nodes Part-reference coordinates [node,3]; caches retain the geometry graph.
        /// @return Shared face integration geometry.
        std::shared_ptr<const SurfaceRuntime> build_runtimes(const torch::Tensor &p_nodes);

    protected:
        /// Evaluates the original surface shape values and derivatives at fixed natural integration points.
        ///
        /// @tparam p_node_count Fixed nodes per face.
        /// @tparam p_coefficient_count Number of row-major polynomial coefficients.
        /// @tparam p_coordinate_count Number of flattened natural point coordinates, divisible by two.
        /// @param[in] p_coefficients Row-major original shape polynomial coefficients [node,term].
        /// @param[in] p_points Row-major natural integration coordinates [q,2].
        /// @return Fixed shape values and two natural derivatives in row-major [q,3,node] order.
        template <std::size_t p_node_count, std::size_t p_coefficient_count, std::size_t p_coordinate_count>
        static constexpr std::array<double, p_coordinate_count / 2 * 3 * p_node_count>
        make_shape(const std::array<double, p_coefficient_count> &p_coefficients,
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
                const std::array<std::array<double, 8>, 3> basis{
                    {{1., g, h, g * h, g * g, h * h, g * g * h, g * h * h},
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

        /// Copies a precomputed shape table and weights into runtime tensor storage.
        ///
        /// @param[in] p_shape Row-major fixed shape values and natural derivatives [q,3,node].
        /// @param[in] p_node_count Fixed nodes per face of this type.
        /// @param[in] p_weights Natural integration weights [q].
        /// @return Independently stored CPU float64 shape values, derivatives and weights.
        static SurfaceQuadrature make_rule(std::span<const double> p_shape, int64_t p_node_count,
                                           std::span<const double> p_weights);

    private:
        std::weak_ptr<const Part> m_parent; ///< Direct model owner.
    };

}  // namespace torchfea
