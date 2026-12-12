#pragma once

#include "part/elements/dimension3/surfaces/base_surface.h"

#include <cstdint>
#include <unordered_map>

namespace torchfea
{
    class T6;

    /// Continuous inputs of T6, currently empty.
    struct T6Parameters final : SurfaceParameters
    {
        using Model = T6; ///< Model accepting these inputs.

        /// @return Independent working parameters.
        T6Parameters clone() const { return *this; }

        /// @return Independent initial parameters.
        T6Parameters detached() const { return *this; }
    };

    /// Part-local face connectivity for T6.
    struct T6Definition final : SurfaceDefinition, std::enable_shared_from_this<T6Definition>
    {
        using Model = T6; ///< Model created by this definition.

        T6Parameters m_parameters; ///< Initial T6 inputs.

        using SurfaceDefinition::SurfaceDefinition;

        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<BaseSurface> create_component() const override;
    };

    /// Prepared integration data for T6.
    class T6Runtime final : public SurfaceRuntime
    {
    public:
        using Model = T6; ///< Model preparing this snapshot.

        using SurfaceRuntime::SurfaceRuntime;
    };

    /// Original 6-node surface interpolation and natural integration rule.
    class T6 final : public BaseSurface
    {
    public:
        using Model = T6; ///< Concrete model.
        using Definition = T6Definition; ///< Persistent inputs.
        using Parameters = T6Parameters; ///< Working inputs.
        using Runtime = T6Runtime; ///< Prepared snapshot.

        static constexpr int64_t m_num_nodes_per_elem = 6;  ///< Fixed nodes per surface element.
        static constexpr int64_t m_num_gaussian = 3;        ///< Fixed natural integration points.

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
        std::shared_ptr<const T6Definition> m_definiition; ///< Retained topology.
        T6Parameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<T6Runtime>> m_runtimes; ///< Snapshots by device.

        /// @param[in] p_definition Topology and initial inputs retained by this model.
        explicit T6(std::shared_ptr<const T6Definition> p_definition)
            : m_definiition(std::move(p_definition)),
              m_parameters(this->m_definiition->m_parameters.detached()) {}

        /// @param[in] p_parameters Inputs supplied through a component reference.
        void set_parameters(const ComponentParameters &p_parameters) override;

        friend struct T6Definition;
    };
}  // namespace torchfea
