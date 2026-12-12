#pragma once

#include "part/elements/base.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <unordered_map>

namespace torchfea
{
    class Element3D;

    class SolidElement;

    /// Three-dimensional natural-coordinate integration rule shared by one solid type.
    struct SolidQuadrature
    {
        torch::Tensor m_derivatives;  ///< Shape derivatives [q,node,natural axis].
        torch::Tensor m_weights;      ///< Natural quadrature weights [q].
    };

    /// Continuous inputs shared by three-dimensional solid blocks.
    struct SolidElementParameters : ElementParameters
    {
        using Model = SolidElement; ///< Model interface using these inputs.
    };

    /// Connectivity and material selection shared by three-dimensional solid definitions.
    struct SolidElementDefinition : ElementDefinition
    {
        using Model = SolidElement; ///< Model interface of this solid block.

        using ElementDefinition::ElementDefinition;
    };

    /// Standalone three-dimensional integration geometry, energy, force and tangent calculations.
    class SolidElementRuntime : public BaseElementRuntime
    {
    public:
        using Model = SolidElement; ///< Model interface preparing this runtime.

        SolidQuadrature m_quadrature;     ///< Natural-coordinate integration rule for this block.
        torch::Tensor m_jacobian;         ///< Reference maps [element,q,3,3].
        torch::Tensor m_indices;          ///< Global displacement indices [element,node,3].
        torch::Tensor m_tangent_indices;  ///< Cached full COO tangent indices [2,nnz].
        torch::Tensor m_gradients;        ///< Spatial shape gradients [element,q,node,3].
        torch::Tensor m_weights;          ///< Reference-volume weights [element,q].
        std::shared_ptr<const MaterialsBaseRuntime> m_material_runtime;  ///< Independent constitutive calculations.

        /// Prepares geometry using the constitutive runtime supplied by the element.
        ///
        /// @param[in] p_element Solid block supplying the integration rule and model inputs.
        /// @param[in] p_nodes Reference coordinates [node,3] on the calculation device.
        /// @param[in] p_offset First coordinate of this block's owner.
        /// @param[in] p_material Constitutive snapshot shared on this device.
        SolidElementRuntime(const SolidElement &p_element, const torch::Tensor &p_nodes, int64_t p_offset,
                         std::shared_ptr<const MaterialsBaseRuntime> p_material);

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
    class SolidElement : public BaseElement
    {
    public:
        using Model = SolidElement; ///< Heterogeneous model interface.
        using Definition = SolidElementDefinition; ///< Family topology.
        using Parameters = SolidElementParameters; ///< Family inputs.
        using Runtime = SolidElementRuntime; ///< Family runtime.

        /// @return Material owned by this solid block.
        MaterialsBase &get_material()
        {
            return *this->m_material;
        }

        /// @return Read-only material owned by this solid block.
        const MaterialsBase &get_material() const
        {
            return *this->m_material;
        }

        /// Provides the original Abaqus face topology for a concrete solid type.
        ///
        /// @return Read-only local node rows in zero-based face order, borrowed from static type data.
        std::span<const std::span<const int64_t>> get_surface_nodes() const override;

        /// Provides the natural-coordinate integration rule for this solid type.
        ///
        /// @return Natural-coordinate integration rule.
        virtual const SolidQuadrature &quadrature() const = 0;

        /// Binds weak parent links throughout this subtree.
        void bind_parents() override;

    protected:
        /// @param[in] p_definition Element topology and initial material definition.
        explicit SolidElement(const ElementDefinition &p_definition);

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

    private:
        std::shared_ptr<MaterialsBase> m_material; ///< Constitutive model owned by this element block.
    };


    /// Continuous inputs of Element3D, currently empty.
    struct Element3DParameters final : SolidElementParameters
    {
        using Model = Element3D; ///< Model accepting these inputs.

        /// @return Independent working parameters.
        Element3DParameters clone() const { return *this; }

        /// @return Independent initial parameters.
        Element3DParameters detached() const { return *this; }
    };

    /// Solid block with a caller-supplied integration rule.
    struct Element3DDefinition final : SolidElementDefinition, std::enable_shared_from_this<Element3DDefinition>
    {
        using Model = Element3D; ///< Model created by this definition.

        Element3DParameters m_parameters; ///< Initial Element3D inputs.
        SolidQuadrature m_quadrature; ///< Natural derivatives and weights for this block.

        using SolidElementDefinition::SolidElementDefinition;

        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<BaseElement> create_component() const override;
    };

    /// Geometry snapshot of a solid using a caller-supplied quadrature rule.
    class Element3DRuntime final : public SolidElementRuntime
    {
    public:
        using Model = Element3D; ///< Model preparing this snapshot.

        using SolidElementRuntime::SolidElementRuntime;
    };

    /// Solid block with a definition-supplied quadrature rule.
    class Element3D : public SolidElement
    {
    public:
        using Model = Element3D; ///< Concrete model.
        using Definition = Element3DDefinition; ///< Persistent inputs.
        using Parameters = Element3DParameters; ///< Working inputs.
        using Runtime = Element3DRuntime; ///< Prepared snapshot.

        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definiition; }

        /// @return Independent working inputs retaining autograd history.
        Parameters get_parameters() const { return this->m_parameters.clone(); }

        /// @param[in] p_parameters Working inputs copied with their autograd history.
        void set_parameters(const Parameters &p_parameters) { this->m_parameters = p_parameters.clone(); }

        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable concrete snapshot.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only concrete snapshot.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Releases the solid and its material snapshots.
        void clear_runtimes() override
        {
            this->m_runtimes.clear();
            this->get_material().clear_runtimes();
        }

        /// @return Natural integration rule retained by this block.
        const SolidQuadrature &quadrature() const override;

        /// @param[in] p_nodes Device-local reference coordinates.
        /// @param[in] p_offset First full coordinate of the block owner.
        /// @return Prepared geometry and constitutive snapshot.
        std::shared_ptr<const BaseElementRuntime> build_runtimes(const torch::Tensor &p_nodes, int64_t p_offset) override;

    private:
        std::shared_ptr<const Element3DDefinition> m_definiition; ///< Retained topology.
        Element3DParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<Element3DRuntime>> m_runtimes; ///< Snapshots by device.

        SolidQuadrature m_rule; ///< Natural integration rule stored on CPU.

        /// @param[in] p_definition Geometry, material and quadrature of this block.
        explicit Element3D(std::shared_ptr<const Element3DDefinition> p_definition);

        /// @param[in] p_parameters Inputs supplied through a component reference.
        void set_parameters(const ComponentParameters &p_parameters) override;

        friend struct Element3DDefinition;
    };
}  // namespace torchfea
