#pragma once

#include "part/elements/base.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace torchfea
{
    class Element3D;

    /// Three-dimensional natural-coordinate integration rule shared by one solid type.
    struct SolidQuadrature
    {
        torch::Tensor m_derivatives;  ///< Shape derivatives [q,node,natural axis].
        torch::Tensor m_weights;      ///< Natural quadrature weights [q].
    };

    /// Standalone three-dimensional integration geometry, energy, force and tangent calculations.
    class Element3DRuntime final : public BaseElementRuntime
    {
    public:
        SolidQuadrature m_quadrature;     ///< Natural-coordinate integration rule for this block.
        torch::Tensor m_jacobian;         ///< Reference maps [element,q,3,3].
        torch::Tensor m_indices;          ///< Global displacement indices [element,node,3].
        torch::Tensor m_tangent_indices;  ///< Cached full COO tangent indices [2,nnz].
        torch::Tensor m_gradients;        ///< Spatial shape gradients [element,q,node,3].
        torch::Tensor m_weights;          ///< Reference-volume weights [element,q].
        std::shared_ptr<const MaterialsBaseRuntime> m_material_runtime;  ///< Independent constitutive calculations.

        /// Counts the prepared elements in this block.
        ///
        /// @return Number of element rows in the runtime index tensor.
        int64_t get_num_elements() const override;

        /// Counts the interpolation nodes used by each prepared element.
        ///
        /// @return Node count from the runtime index tensor.
        int64_t get_num_nodes_per_element() const override;

        /// Prepares standalone element geometry, indexing and constitutive calculations.
        ///
        /// @param[in] p_element Solid block supplying its connectivity, integration rule and material.
        /// @param[in] p_nodes Reference coordinates [node,3] on the calculation device.
        /// @param[in] p_offset Start of the coordinate owner in the full displacement vector.
        Element3DRuntime(const Element3D &p_element, const torch::Tensor &p_nodes, int64_t p_offset = 0);

        /// Prepares a part-local block sharing its material with other blocks of this part.
        ///
        /// @param[in] p_element Solid block supplying its connectivity, integration rule and material.
        /// @param[in] p_nodes Part reference coordinates [node,3] on the calculation device.
        /// @param[in,out] p_material Slot for this material in the current part preparation.
        Element3DRuntime(const Element3D &p_element, const torch::Tensor &p_nodes,
                         std::shared_ptr<const MaterialsBaseRuntime> &p_material);

        /// Copies the cached reference isoparametric mapping Jacobians.
        ///
        /// @return Independent graph-connected reference maps [element,q,3,3].
        torch::Tensor get_jacobian() const;

        /// Copies the cached reference shape-function gradients.
        ///
        /// @return Independent graph-connected shape gradients [element,q,node,3].
        torch::Tensor get_gradients() const;

        /// Copies the cached reference-volume quadrature weights.
        ///
        /// @return Independent graph-connected reference-volume weights [element,q].
        torch::Tensor get_weights() const;

        /// Updates the independent-coordinate requirements of this component.
        ///
        /// @param[in,out] p_mask Independent full-coordinate mask.
        void set_required_DoFs(torch::Tensor &p_mask) const override;

        /// Evaluates the potential energy of this component.
        ///
        /// @param[in] p_rgc Full displacement vector.
        /// @return Integrated strain energy of this element block.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Evaluates this component's force entries in full coordinates.
        ///
        /// @param[in] p_rgc Full displacement vector.
        /// @return Internal force contributions in full coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// Evaluates force and its consistent full-coordinate tangent together.
        ///
        /// @param[in] p_rgc Full displacement vector.
        /// @return Internal force and consistent tangent.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

    private:
        /// Prepares geometry and constructs the assigned material when a shared snapshot is absent.
        ///
        /// @param[in] p_element Solid block supplying the integration rule and model inputs.
        /// @param[in] p_nodes Reference coordinates [node,3] on the calculation device.
        /// @param[in] p_offset First coordinate of this block's owner.
        /// @param[in] p_material Constitutive snapshot from the current preparation, if available.
        Element3DRuntime(const Element3D &p_element, const torch::Tensor &p_nodes, int64_t p_offset,
                         std::shared_ptr<const MaterialsBaseRuntime> p_material);

        /// Evaluates deformation gradients using the current full displacements.
        ///
        /// @param[in] p_rgc Full displacement vector.
        /// @return Deformation gradients [element,q,3,3].
        torch::Tensor _deformation(const torch::Tensor &p_rgc) const;

        /// Evaluates force and the optional consistent tangent at one configuration.
        ///
        /// @param[in] p_rgc Full displacement vector.
        /// @param[in] p_tangent Whether to evaluate the consistent tangent.
        /// @return Internal force and optional tangent from the same state.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent) const;
    };

    /// Three-dimensional element inputs and fixed interpolation metadata preparing a calculation runtime.
    class Element3D : public TypedComponent<ElementDefinition, EmptyParameters, Element3DRuntime, BaseElement>
    {
    public:
        using TypedComponent::TypedComponent;

        /// Creates a calculation component using an existing natural integration rule.
        ///
        /// @param[in] p_definition Connectivity and material of the source element block.
        /// @param[in] p_quadrature Read-only natural integration rule retained by tensor handles.
        /// @param[in] p_parameters Independent continuous inputs of this element block.
        Element3D(ElementDefinition p_definition, const SolidQuadrature &p_quadrature,
                  const EmptyParameters &p_parameters = {});

        /// Provides the natural-coordinate integration rule for this solid type.
        ///
        /// @return Natural-coordinate integration rule.
        virtual const SolidQuadrature &quadrature() const;

        /// Provides the original Abaqus face topology for a concrete solid type.
        ///
        /// @return Read-only local node rows in zero-based face order, borrowed from static type data.
        std::span<const std::span<const int64_t>> get_surface_nodes() const override;

        /// Constructs the solid integration runtime for this part-local block.
        ///
        /// @param[in] p_nodes Reference coordinates [node,3] on the calculation device.
        /// @param[in,out] p_material Shared constitutive snapshot for this material.
        /// @return Prepared solid calculations.
        std::shared_ptr<const BaseElementRuntime>
        create_runtime(const torch::Tensor &p_nodes, std::shared_ptr<const MaterialsBaseRuntime> &p_material) const override;

        /// Refreshes geometry, named references and caches for this component.
        ///
        /// @param[in] p_nodes Reference coordinates [node,3].
        /// @param[in] p_offset Start of this instance in the full displacement vector.
        void build_runtimes(const torch::Tensor &p_nodes, int64_t p_offset) override;

    private:
        SolidQuadrature m_rule;  ///< Fixed natural integration rule for a generic solid block.

    protected:
        /// Evaluates the original polynomial derivatives at fixed natural integration points.
        ///
        /// @tparam p_node_count Fixed nodes per element.
        /// @tparam p_coefficient_count Number of row-major polynomial coefficients.
        /// @tparam p_coordinate_count Number of flattened natural point coordinates, divisible by three.
        /// @param[in] p_coefficients Row-major shape polynomial coefficients [node,term].
        /// @param[in] p_points Row-major natural integration coordinates [q,3].
        /// @return Fixed natural-gradient table in row-major [q,node,3] order.
        template <std::size_t p_node_count, std::size_t p_coefficient_count, std::size_t p_coordinate_count>
        static constexpr std::array<double, p_coordinate_count * p_node_count>
        make_derivatives(const std::array<double, p_coefficient_count> &p_coefficients,
                         const std::array<double, p_coordinate_count> &p_points)
        {
            static_assert(p_node_count > 0);
            static_assert(p_coefficient_count > 0 && p_coefficient_count % p_node_count == 0);
            static_assert(p_coordinate_count % 3 == 0);
            /// Monomial exponents in the original solid shape-polynomial order.
            constexpr std::array<std::array<int, 3>, 20> powers{
                {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0}, {0, 1, 1}, {1, 0, 1},
                 {2, 0, 0}, {0, 2, 0}, {0, 0, 2}, {2, 1, 0}, {1, 2, 0}, {0, 2, 1}, {0, 1, 2},
                 {1, 0, 2}, {2, 0, 1}, {1, 1, 1}, {3, 0, 0}, {0, 3, 0}, {0, 0, 3}}};
            /// Fixed number of polynomial terms per node.
            constexpr std::size_t term_count = p_coefficient_count / p_node_count;
            static_assert(term_count <= powers.size());
            std::array<double, p_coordinate_count * term_count> monomial_derivatives{};
            for (std::size_t point_index = 0; point_index < p_coordinate_count / 3; ++point_index)
            {
                for (std::size_t term = 0; term < term_count; ++term)
                {
                    for (std::size_t axis = 0; axis < 3; ++axis)
                    {
                        double value = static_cast<double>(powers[term][axis]);
                        for (std::size_t dimension = 0; dimension < 3; ++dimension)
                        {
                            const int power = powers[term][dimension] - (dimension == axis);
                            double factor = 1.;
                            for (int product = 0; product < power; ++product)
                            {
                                factor *= p_points[point_index * 3 + dimension];
                            }
                            value *= factor;
                        }
                        monomial_derivatives[(point_index * term_count + term) * 3 + axis] = value;
                    }
                }
            }
            std::array<double, p_coordinate_count * p_node_count> derivatives{};
            for (std::size_t point_index = 0; point_index < p_coordinate_count / 3; ++point_index)
            {
                for (std::size_t node = 0; node < p_node_count; ++node)
                {
                    for (std::size_t axis = 0; axis < 3; ++axis)
                    {
                        double value = 0.;
                        for (std::size_t term = 0; term < term_count; ++term)
                        {
                            value += monomial_derivatives[(point_index * term_count + term) * 3 + axis] *
                                     p_coefficients[node * term_count + term];
                        }
                        derivatives[(point_index * p_node_count + node) * 3 + axis] = value;
                    }
                }
            }
            return derivatives;
        }

        /// Copies a precomputed natural-gradient table and weights into runtime tensor storage.
        ///
        /// @param[in] p_derivatives Row-major fixed natural gradients [q,node,3].
        /// @param[in] p_node_count Fixed number of nodes in this solid type.
        /// @param[in] p_weights Natural integration weights [q].
        /// @return Independently stored CPU float64 derivatives and weights for runtime calculations.
        static SolidQuadrature make_rule(std::span<const double> p_derivatives, int64_t p_node_count,
                                         std::span<const double> p_weights);
    };
}  // namespace torchfea
