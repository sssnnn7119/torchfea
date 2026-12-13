#pragma once

#include "part/surface/base_surface.h"

#include <cstdint>
#include <unordered_map>

namespace torchfea
{
    class T3;

    /// Continuous inputs of T3, currently empty.
    struct T3Parameters final : BaseSurfaceParameters
    {
        using Model = T3; ///< Model accepting these inputs.

        /// Creates an empty record for a working parameter copy.
        ///
        /// @return Independent working parameters.
        T3Parameters clone() const { return *this; }

        /// Creates an empty record for model initialization.
        ///
        /// @return Independent initial parameters.
        T3Parameters detached() const { return *this; }
    };

    /// Part-local face connectivity for T3.
    struct T3Definition final : BaseSurfaceDefinition, std::enable_shared_from_this<T3Definition>
    {
        using Model = T3; ///< Model created by this definition.

        T3Parameters m_parameters; ///< Initial T3 inputs.

        using BaseSurfaceDefinition::BaseSurfaceDefinition;

        /// Creates the T3 face group model and initializes its working parameters from the definition.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<BaseSurface> create_component() const override;
    };

    /// Prepared integration data for T3.
    class T3Runtime final : public BaseSurfaceRuntime
    {
    public:
        using Model = T3; ///< Model preparing this snapshot.

        using BaseSurfaceRuntime::BaseSurfaceRuntime;

        friend class T3;
    };

    /// Original 3-node surface interpolation and natural integration rule.
    class T3 final : public BaseSurface
    {
    public:
        using Model = T3; ///< Concrete model.
        using Definition = T3Definition; ///< Persistent inputs.
        using Parameters = T3Parameters; ///< Working inputs.
        using Runtime = T3Runtime; ///< Prepared snapshot.

        static constexpr int64_t m_num_nodes_per_elem = 3;  ///< Fixed nodes per surface element.
        static constexpr int64_t m_num_gaussian = 1;        ///< Fixed natural integration points.

        /// Reads the face connectivity in part-local node order.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definiition; }

        /// Returns the empty parameter record used by this T3 face group.
        ///
        /// @return A separate parameter record with no continuous fields.
        Parameters get_parameters() const { return this->m_parameters.clone(); }

        /// Accepts the empty input record for this T3 face group without changing its topology.
        ///
        /// @param[in] p_parameters Empty parameter record for this component type.
        /// @throws c10::Error If the record does not match this model's Parameters type.
        void set_parameters(const ComponentParameters &p_parameters) override;

        /// Accesses the existing T3 face group runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// Reads the prepared T3 face group for the requested device without rebuilding it.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Keeps this device's T3 face group runtime alive across later rebuilds.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        /// @throws std::out_of_range If this device has no prepared runtime.
        std::shared_ptr<const BaseSurfaceRuntime> get_shared_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Releases the prepared snapshots of this model.
        void clear_runtimes() override { this->m_runtimes.clear(); }

        /// Provides this surface type's original shape values, derivatives and integration weights.
        ///
        /// @return Shared read-only CPU float64 shape data and natural weights.
        const SurfaceQuadrature &quadrature() const override;

    private:
        std::shared_ptr<const T3Definition> m_definiition; ///< Retained topology.
        T3Parameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<T3Runtime>> m_runtimes; ///< Snapshots by device.

        /// Retains the T3 face group definition and initializes its working inputs.
        ///
        /// @param[in] p_definition Topology and initial inputs retained by this model.
        explicit T3(std::shared_ptr<const T3Definition> p_definition)
            : m_definiition(std::move(p_definition)),
              m_parameters(this->m_definiition->m_parameters.detached()) {}

        /// Registers the local face rows for coordinate activation.
        ///
        /// @param[in] p_nodes Complete part coordinates on the calculation device.
        /// @return Shared face runtime awaiting integration.
        std::shared_ptr<BaseSurfaceRuntime> create_runtime(const torch::Tensor &p_nodes) override
        {
            const auto runtime = std::shared_ptr<Runtime>(
                new Runtime(this->get_definition(), p_nodes, this->quadrature()));
            this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
            return runtime;
        }

        friend struct T3Definition;
    };
}  // namespace torchfea
