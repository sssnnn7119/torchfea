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
        torch::Tensor m_shape;        ///< Interpolation values [q,node] for volume loads.
    };

    /// Continuous inputs shared by three-dimensional solid blocks.
    struct Element3DParameters : ElementParameters
    {
        using Model = Element3D; ///< Model interface using these inputs.
    };

    /// Connectivity and material selection shared by three-dimensional solid definitions.
    struct Element3DDefinition : ElementDefinition
    {
        using Model = Element3D; ///< Model interface of this solid block.

        using ElementDefinition::ElementDefinition;
    };

    /// Three-dimensional integration geometry, energy, force and tangent calculations.
    class Element3DRuntime : public BaseElementRuntime
    {
    public:
        using Model = Element3D; ///< Model interface preparing this runtime.

        SolidQuadrature m_quadrature;     ///< Natural-coordinate integration rule for this block.
        torch::Tensor m_jacobian;         ///< Reference maps [element,q,3,3].
        torch::Tensor m_force_indices;          ///< Part-local displacement indices [element,node,3].
        torch::Tensor m_tangent_indices;  ///< One 3x3 COO block per connected node pair.
        torch::Tensor m_index_matrix_coalesce; ///< Local [element,a,b] to unique node-pair block.
        torch::Tensor m_gradients;        ///< Spatial shape gradients [element,q,node,3].
        torch::Tensor m_weights;          ///< Reference-volume weights [element,q].
        std::map<std::string, std::shared_ptr<const MaterialsBaseRuntime>> m_materials_runtime; ///< Named laws.
        std::map<std::string, torch::Tensor> m_material_element_indices; ///< Device-local row selections.

        /// Activates all three translations of each node in the solid connectivity, including midside nodes.
        ///
        /// @param[in,out] p_mask Instance-local CPU mask in node-major XYZ order.
        void set_required_DoFs(torch::Tensor &p_mask) const override;

        /// Counts the prepared elements in this block.
        ///
        /// @return Number of element rows in the runtime index tensor.
        int64_t get_num_elements() const override;

        /// Counts the interpolation nodes used by each prepared element.
        ///
        /// @return Node count from the runtime index tensor.
        int64_t get_num_nodes_per_element() const override;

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

        /// @return Reference integration points [element,q,3] in part coordinates.
        torch::Tensor get_gaussian_points() const;

        /// @return Independent interpolation values [q,node].
        torch::Tensor get_shape_functions() const;

        /// @param[in] p_displacement Part-local nodal displacements, flat or [node,3].
        /// @return Deformation gradients [element,q,3,3].
        torch::Tensor get_deformation_gradient(const torch::Tensor &p_displacement) const;

        /// @param[in] p_displacement Part-local nodal displacements, flat or [node,3].
        /// @return Stored energy per reference volume [element,q], summed over active materials.
        torch::Tensor get_strain_energy_density(const torch::Tensor &p_displacement) const;

        /// @param[in] p_displacement Part-local nodal displacements, flat or [node,3].
        /// @return First Piola stress P [element,q,3,3] in part coordinates.
        torch::Tensor get_first_piola_stress(const torch::Tensor &p_displacement) const;

        /// Integrates the material strain energy over the reference volume at the block's quadrature points.
        ///
        /// @param[in] p_rgc Part-local displacement vector.
        /// @return Integrated strain energy of this element block.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Integrates material stress to obtain the internal nodal forces for this solid block.
        ///
        /// @param[in] p_rgc Part-local displacement vector.
        /// @return Internal force contributions in full coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// Integrates internal force and stiffness and merges repeated node pairs within the block.
        ///
        /// @param[in] p_rgc Part-local displacement vector.
        /// @return Internal force and consistent tangent.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

    protected:
        /// Retains the immutable connectivity used for both activation and integration.
        ///
        /// @param[in] p_definition Solid topology including any promoted midside nodes.
        /// @param[in] p_nodes Reference coordinates including promoted nodes on the calculation device.
        /// @param[in] p_rule Natural-coordinate derivatives and weights for this element type.
        /// @param[in] p_materials Constitutive snapshots shared on this device.
        Element3DRuntime(std::shared_ptr<const Element3DDefinition> p_definition, const torch::Tensor &p_nodes,
                         const SolidQuadrature &p_rule,
                         std::map<std::string, std::shared_ptr<const MaterialsBaseRuntime>> p_materials);

    private:
        std::shared_ptr<const Element3DDefinition> m_element_def; ///< Shared topology for this snapshot.
        torch::Tensor m_reference_nodes; ///< Shared reference coordinates for on-demand point interpolation.

        /// Combines constitutive contributions from all named regions.
        /// @param[in] p_F Deformation gradients [element,q,3,3].
        /// @param[in] p_tangent Whether to compute the consistent tangent.
        /// @return First Piola stress and optional tangent in part coordinates.
        std::pair<torch::Tensor, torch::Tensor> _constitutive(const torch::Tensor &p_F, bool p_tangent) const;

        /// Evaluates force and the optional consistent tangent at one configuration.
        ///
        /// @param[in] p_rgc Part-local displacement vector.
        /// @param[in] p_tangent Whether to evaluate the consistent tangent.
        /// @return Internal force and optional tangent from the same state.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent) const;

        /// Evaluates integration geometry and scatter indices after numbering.
        void initialize() override;
    };

    /// Three-dimensional element inputs and fixed interpolation metadata preparing a calculation runtime.
    class Element3D : public BaseElement
    {
    public:
        using Model = Element3D; ///< Heterogeneous model interface.
        using Definition = Element3DDefinition; ///< Family topology.
        using Parameters = Element3DParameters; ///< Family inputs.
        using Runtime = Element3DRuntime; ///< Family runtime.

        /// Exposes the solid block's connectivity and material assignment.
        ///
        /// @return Connectivity and material selection of this solid block.
        const Element3DDefinition &get_definition() const override = 0;

        /// Accesses the existing component runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable integration data for this block.
        /// @throws std::out_of_range If this device has no prepared runtime.
        Element3DRuntime &get_runtime(torch::Device p_device = torch::kCPU) override = 0;

        /// Accesses the existing component runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only integration data for this block.
        /// @throws std::out_of_range If this device has no prepared runtime.
        const Element3DRuntime &get_runtime(torch::Device p_device = torch::kCPU) const override = 0;

        /// Interpolates reference points before runtime creation, including promoted midside nodes.
        /// @return Graph-connected CPU coordinates [element,q,3] from the current part parameters.
        torch::Tensor get_gaussian_points() const;

        /// Selects a working law for parameter edits.
        /// @param[in] p_name Name, optional only for a single law.
        /// @return Material owned by this block.
        MaterialsBase &get_material(const std::string &p_name = {});

        /// Reads one working law.
        /// @param[in] p_name Name, optional only for a single law.
        /// @return Read-only material owned by this block.
        const MaterialsBase &get_material(const std::string &p_name = {}) const;

        /// Clears all named constitutive snapshots for this block.
        void clear_runtimes() override;

        /// Provides the natural-coordinate integration rule for this solid type.
        ///
        /// @return Natural-coordinate integration rule.
        virtual const SolidQuadrature &quadrature() const = 0;

    protected:
        /// Creates and validates the material snapshot for this solid block.
        ///
        /// @param[in] p_device Device selected by the owning part.
        /// @return Constitutive data shared with the block runtime.
        std::map<std::string, std::shared_ptr<const MaterialsBaseRuntime>> _create_material_runtimes(torch::Device p_device);

        /// Creates the material model associated with this solid element block.
        ///
        /// @param[in] p_definition Element topology and initial material definition.
        explicit Element3D(const Element3DDefinition &p_definition);

        /// Evaluates shape functions and their natural derivatives at each fixed integration point.
        ///
        /// @tparam p_node_count Fixed nodes per element.
        /// @tparam p_coefficient_count Number of row-major polynomial coefficients.
        /// @tparam p_coordinate_count Number of flattened natural point coordinates, divisible by three.
        /// @param[in] p_coefficients Row-major shape polynomial coefficients [node,term].
        /// @param[in] p_points Row-major natural integration coordinates [q,3].
        /// @return Values and natural gradients in row-major [q,node,4] order.
        template <std::size_t p_node_count, std::size_t p_coefficient_count, std::size_t p_coordinate_count>
        static constexpr std::array<double, p_coordinate_count / 3 * p_node_count * 4>
        make_shape(const std::array<double, p_coefficient_count> &p_coefficients,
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
            std::array<double, p_coordinate_count / 3 * term_count * 4> monomial_shape{};
            for (std::size_t point_index = 0; point_index < p_coordinate_count / 3; ++point_index)
            {
                for (std::size_t term = 0; term < term_count; ++term)
                {
                    for (std::size_t axis = 0; axis < 4; ++axis)
                    {
                        double value = axis == 0 ? 1. : static_cast<double>(powers[term][axis - 1]);
                        for (std::size_t dimension = 0; dimension < 3; ++dimension)
                        {
                            const int power = powers[term][dimension] - (dimension + 1 == axis);
                            double factor = 1.;
                            for (int product = 0; product < power; ++product)
                            {
                                factor *= p_points[point_index * 3 + dimension];
                            }
                            value *= factor;
                        }
                        monomial_shape[(point_index * term_count + term) * 4 + axis] = value;
                    }
                }
            }
            std::array<double, p_coordinate_count / 3 * p_node_count * 4> shape{};
            // Avoid repeated std::array accessor calls in Clang's constexpr evaluation of C3D20.
            const auto *const monomials = monomial_shape.data();
            const auto *const coefficients = p_coefficients.data();
            for (std::size_t point_index = 0; point_index < p_coordinate_count / 3; ++point_index)
            {
                for (std::size_t node = 0; node < p_node_count; ++node)
                {
                    for (std::size_t axis = 0; axis < 4; ++axis)
                    {
                        double value = 0.;
                        for (std::size_t term = 0; term < term_count; ++term)
                        {
                            value += monomials[(point_index * term_count + term) * 4 + axis] *
                                     coefficients[node * term_count + term];
                        }
                        shape[(point_index * p_node_count + node) * 4 + axis] = value;
                    }
                }
            }
            return shape;
        }

        /// Copies a precomputed shape table and weights into runtime tensor storage.
        ///
        /// @param[in] p_shape Row-major fixed values and natural gradients [q,node,4].
        /// @param[in] p_node_count Fixed number of nodes in this solid type.
        /// @param[in] p_weights Natural integration weights [q].
        /// @return Independently stored CPU float64 shape data and weights for runtime calculations.
        static SolidQuadrature make_rule(std::span<const double> p_shape, int64_t p_node_count,
                                         std::span<const double> p_weights);

    private:
        std::map<std::string, std::shared_ptr<MaterialsBase>> m_materials; ///< Constitutive model owned by this element block.

        /// Binds this solid to its part and its material to this solid.
        ///
        /// @param[in] p_parent Part that owns this solid block.
        void bind_parent(std::weak_ptr<const Part> p_parent) override;
    };
}  // namespace torchfea
