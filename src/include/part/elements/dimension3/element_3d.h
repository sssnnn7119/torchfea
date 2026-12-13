#pragma once

#include "part/elements/base.h"
#include "part/elements/dimension3/element_energy.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <unordered_map>

namespace torchfea
{
    class Element3D;

    /// Three-dimensional natural-coordinate integration rule shared by one solid type.
    struct SolidQuadrature
    {
        torch::Tensor m_derivatives;  ///< Shape derivatives [q,node,natural axis].
        torch::Tensor m_weights;      ///< Natural quadrature weights [q].
        torch::Tensor m_shape;        ///< Interpolation values [q,node] for volume loads.
        torch::Tensor m_natural_hessians; ///< Shared CPU second derivatives [q,node,3,3].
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

        /// @tparam D Concrete material-independent element energy.
        /// @param[in] p_definition Energy law and initial inputs.
        /// @param[in] p_name Optional unique name within this block.
        /// @return Assigned energy name.
        template <class D> requires std::is_base_of_v<ElementEnergyDefinition, D>
        std::string add_energy(D p_definition, std::string p_name = {})
        {
            return _add(this->m_energies_def, std::move(p_definition), std::move(p_name));
        }

        /// Retains a polymorphic definition supplied through the C API.
        /// @param[in] p_definition Immutable energy law.
        /// @param[in] p_name Unique name in this block.
        void add_energy(std::shared_ptr<const ElementEnergyDefinition> p_definition, const std::string &p_name)
        {
            TORCH_CHECK(p_definition && !p_name.empty(), "Expected a named energy definition.");
            TORCH_CHECK(this->m_energies_def.emplace(p_name, std::move(p_definition)).second,
                        "Duplicate energy definition: ", p_name);
        }

        /// Removes a named energy from subsequent model builds.
        /// @param[in] p_name Name assigned by add_energy.
        /// @return Whether an energy was removed.
        bool delete_energy(const std::string &p_name) { return this->m_energies_def.erase(p_name) != 0; }

        /// @param[in] p_name Name assigned by add_energy.
        /// @return Immutable energy definition retained by the block.
        const ElementEnergyDefinition &get_energy(const std::string &p_name) const
        {
            return *this->m_energies_def.at(p_name);
        }

        /// @return Named energy terms independent of material regions.
        const auto &get_energies() const noexcept { return this->m_energies_def; }

        /// Writes connectivity, named materials, material regions and independent energies.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores the common solid fields into a newly created empty block.
        /// @param[in,out] p_in Archive member positioned after the solid type tag.
        void deserialize(archive::Reader &p_in);

    private:
        std::map<std::string, std::shared_ptr<const ElementEnergyDefinition>> m_energies_def; ///< Block energies.

        friend class Part;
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

        /// Transforms natural second derivatives, including the curvature of the reference mapping.
        /// @return Graph-connected reference Hessians [element,q,node,3,3].
        torch::Tensor get_shape_hessians() const;

        /// @param[in] p_name Energy name assigned by the block definition.
        /// @return Prepared energy term on this device.
        const ElementEnergyRuntime &get_energy(const std::string &p_name) const;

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

        /// Integrates material energy and includes the optional additional block energy.
        ///
        /// @param[in] p_rgc Part-local displacement vector.
        /// @return Integrated strain energy of this element block.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Combines integrated material stress and optional additional internal nodal forces.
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
        Element3DRuntime(std::shared_ptr<const Element3DDefinition> p_definition, const torch::Tensor &p_nodes,
                         const SolidQuadrature &p_rule);

    private:
        std::shared_ptr<const Element3DDefinition> m_element_def; ///< Shared topology for this snapshot.
        std::map<std::string, std::shared_ptr<ElementEnergyRuntime>> m_energies_runtime; ///< Local energy terms.
        torch::Tensor m_reference_nodes; ///< Shared reference coordinates for on-demand point interpolation.

        /// @param[in] p_displacement Flat or nodal part-local displacement.
        /// @return Gathered block displacement [element,node,3].
        torch::Tensor _local_displacement(const torch::Tensor &p_displacement) const;

        /// @param[in] p_u Block-local displacement [element,node,3].
        /// @return Material energy density [element,q] for all material regions.
        torch::Tensor _material_energy_density(const torch::Tensor &p_u) const;

        /// @param[in] p_u Block-local displacement [element,node,3].
        /// @return Deformation gradients [element,q,3,3].
        torch::Tensor _deformation_gradient(const torch::Tensor &p_u) const;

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

        friend class Element3D;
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
        Element3DRuntime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// Accesses the existing component runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only integration data for this block.
        /// @throws std::out_of_range If this device has no prepared runtime.
        const Element3DRuntime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Retains this device's solid block and child snapshots across rebuilds.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Shared read-only snapshot for this block.
        /// @throws std::out_of_range If this device has no prepared runtime.
        std::shared_ptr<const Element3DRuntime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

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

        /// @param[in] p_name Energy name assigned by the block definition.
        /// @return Editable energy term.
        ElementEnergy &get_energy(const std::string &p_name);

        /// @param[in] p_name Energy name assigned by the block definition.
        /// @return Read-only energy term.
        const ElementEnergy &get_energy(const std::string &p_name) const;

        /// Clears the device caches of this solid and all its materials and energy terms.
        void clear_runtimes() override final;

        /// Provides the natural-coordinate integration rule for this solid type.
        ///
        /// @return Natural-coordinate integration rule.
        virtual const SolidQuadrature &quadrature() const = 0;

    protected:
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
            /// Fixed number of polynomial terms per node.
            constexpr std::size_t term_count = p_coefficient_count / p_node_count;
            static_assert(term_count <= m_powers.size());
            std::array<double, p_coordinate_count / 3 * term_count * 4> monomial_shape{};
            for (std::size_t point_index = 0; point_index < p_coordinate_count / 3; ++point_index)
            {
                for (std::size_t term = 0; term < term_count; ++term)
                {
                    for (std::size_t axis = 0; axis < 4; ++axis)
                    {
                        double value = axis == 0 ? 1. : static_cast<double>(m_powers[term][axis - 1]);
                        for (std::size_t dimension = 0; dimension < 3; ++dimension)
                        {
                            const int power = m_powers[term][dimension] - (dimension + 1 == axis);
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

        /// Evaluates the symmetric second derivatives of each shape polynomial.
        /// @tparam A Nodes per element.
        /// @tparam C Number of coefficients in the flattened polynomial table.
        /// @tparam N Number of coordinates in the flattened integration point table.
        /// @param[in] p_coefficients Polynomial coefficients [node,term].
        /// @param[in] p_points Natural coordinates [q,3].
        /// @return Flattened natural Hessians [q,node,3,3].
        template <std::size_t A, std::size_t C, std::size_t N>
        static constexpr auto make_shape_hessians(const std::array<double, C> &p_coefficients,
                                                   const std::array<double, N> &p_points)
        {
            static_assert(C % A == 0 && C / A <= m_powers.size() && N % 3 == 0);
            std::array<double, N / 3 * A * 9> values{};
            auto *const result = values.data();
            const auto *const coefficients = p_coefficients.data();
            for (std::size_t term = 0; term < C / A; ++term)
            {
                const auto &powers = m_powers[term];
                for (int i = 0; i < 3; ++i)
                {
                    for (int j = i; j < 3; ++j)
                    {
                        const int factor = powers[i] * (powers[j] - (i == j));
                        if (!factor)
                        {
                            continue;
                        }
                        for (std::size_t q = 0; q < N / 3; ++q)
                        {
                            double value = factor;
                            for (int k = 0; k < 3; ++k)
                            {
                                for (int n = (k == i) + (k == j); n < powers[k]; ++n)
                                {
                                    value *= p_points[3 * q + k];
                                }
                            }
                            for (std::size_t a = 0; a < A; ++a)
                            {
                                auto *const row = result + (q * A + a) * 9;
                                row[3 * i + j] += value * coefficients[a * (C / A) + term];
                                row[3 * j + i] = row[3 * i + j];
                            }
                        }
                    }
                }
            }
            return values;
        }

        /// Copies a precomputed shape table and weights into runtime tensor storage.
        ///
        /// @param[in] p_shape Row-major fixed values and natural gradients [q,node,4].
        /// @param[in] p_hessians Natural second derivatives [q,node,3,3].
        /// @param[in] p_node_count Fixed number of nodes in this solid type.
        /// @param[in] p_weights Natural integration weights [q].
        /// @return Independently stored CPU float64 shape data and weights for runtime calculations.
        static SolidQuadrature make_rule(std::span<const double> p_shape, std::span<const double> p_hessians,
                                         int64_t p_node_count, std::span<const double> p_weights);

        /// Shared monomial exponents. The last three terms complete the C3D20 serendipity basis.
        static constexpr std::array<std::array<int, 3>, 23> m_powers{
            {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0}, {0, 1, 1}, {1, 0, 1},
             {2, 0, 0}, {0, 2, 0}, {0, 0, 2}, {2, 1, 0}, {1, 2, 0}, {0, 2, 1}, {0, 1, 2},
             {1, 0, 2}, {2, 0, 1}, {1, 1, 1}, {3, 0, 0}, {0, 3, 0}, {0, 0, 3},
             {2, 1, 1}, {1, 2, 1}, {1, 1, 2}}};

    private:
        std::map<std::string, std::shared_ptr<ElementEnergy>> m_energies; ///< Independent energy terms.
        std::map<std::string, std::shared_ptr<MaterialsBase>> m_materials; ///< Constitutive model owned by this element block.
        std::unordered_map<torch::Device, std::shared_ptr<Element3DRuntime>> m_runtimes; ///< Snapshots by device.

        /// Builds the solid and its child snapshots before assembly numbering.
        ///
        /// @param[in] p_nodes Part reference coordinates on the requested device.
        /// @return Cached solid snapshot shared with the parent PartRuntime.
        std::shared_ptr<BaseElementRuntime> create_runtime(const torch::Tensor &p_nodes) override final;

        /// Allocates the concrete solid snapshot without building its children.
        ///
        /// @param[in] p_nodes Device-local reference coordinates of the owning part.
        /// @return Concrete solid runtime with its topology and quadrature rule.
        virtual std::shared_ptr<Element3DRuntime> _make_runtime(const torch::Tensor &p_nodes) const = 0;

        /// Binds the solid to its part and its material and energy children to the solid.
        ///
        /// @param[in] p_parent Part that owns this solid block.
        void bind_parent(std::weak_ptr<const Part> p_parent) override;
    };
}  // namespace torchfea
