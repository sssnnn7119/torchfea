#pragma once

#include "part/elements/dimension3/surfaces/base_surface.h"

#include <cstdint>
#include <unordered_map>

namespace torchfea
{
    class Q8;

    /// Continuous inputs of Q8, currently empty.
    struct Q8Parameters final : SurfaceParameters
    {
        using Model = Q8; ///< Model accepting these inputs.

        /// @return Independent working parameters.
        Q8Parameters clone() const { return *this; }

        /// @return Independent initial parameters.
        Q8Parameters detached() const { return *this; }
    };

    /// Part-local face connectivity for Q8.
    struct Q8Definition final : SurfaceDefinition, std::enable_shared_from_this<Q8Definition>
    {
        using Model = Q8; ///< Model created by this definition.

        Q8Parameters m_parameters; ///< Initial Q8 inputs.

        using SurfaceDefinition::SurfaceDefinition;

        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<BaseSurface> create_component() const override;
    };

    /// Prepared integration data for Q8.
    class Q8Runtime final : public SurfaceRuntime
    {
    public:
        using Model = Q8; ///< Model preparing this snapshot.

        using SurfaceRuntime::SurfaceRuntime;
    };

    /// Original 8-node surface interpolation and natural integration rule.
    class Q8 final : public BaseSurface
    {
    public:
        using Model = Q8; ///< Concrete model.
        using Definition = Q8Definition; ///< Persistent inputs.
        using Parameters = Q8Parameters; ///< Working inputs.
        using Runtime = Q8Runtime; ///< Prepared snapshot.

        static constexpr int64_t m_num_nodes_per_elem = 8;  ///< Fixed nodes per surface element.
        static constexpr int64_t m_num_gaussian = 9;        ///< Fixed natural integration points.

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
        std::shared_ptr<const SurfaceRuntime> get_shared_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Releases the prepared snapshots of this model.
        void clear_runtimes() override { this->m_runtimes.clear(); }

        /// @param[in] p_nodes Reference coordinates on the calculation device.
        /// @return Prepared integration snapshot shared with the parent.
        std::shared_ptr<const SurfaceRuntime> build_runtimes(const torch::Tensor &p_nodes) override
        {
            const auto runtime = std::make_shared<Runtime>(this->get_definition(), this->quadrature(), p_nodes);
            this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
            return runtime;
        }

        /// Provides this surface type's original shape values, derivatives and integration weights.
        ///
        /// @return Shared read-only CPU float64 shape data and natural weights.
        const SurfaceQuadrature &quadrature() const override;

    private:
        std::shared_ptr<const Q8Definition> m_definiition; ///< Retained topology.
        Q8Parameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<Q8Runtime>> m_runtimes; ///< Snapshots by device.

        /// @param[in] p_definition Topology and initial inputs retained by this model.
        explicit Q8(std::shared_ptr<const Q8Definition> p_definition)
            : m_definiition(std::move(p_definition)),
              m_parameters(this->m_definiition->m_parameters.detached()) {}

        /// @param[in] p_parameters Inputs supplied through a component reference.
        void set_parameters(const ComponentParameters &p_parameters) override;

        friend struct Q8Definition;
    };
}  // namespace torchfea
