#pragma once

#include "part/elements/dimension3/element_3d.h"

#include <array>
#include <cstdint>
#include <span>
#include <unordered_map>

namespace torchfea
{
    class C3D10;

    /// Continuous inputs of C3D10, currently empty.
    struct C3D10Parameters final : Element3DParameters
    {
        using Model = C3D10; ///< Model accepting these inputs.

        /// Creates an empty record for a working parameter copy.
        ///
        /// @return Independent working parameters.
        C3D10Parameters clone() const { return *this; }

        /// Creates an empty record for model initialization.
        ///
        /// @return Independent initial parameters.
        C3D10Parameters detached() const { return *this; }
    };

    /// Connectivity and material inputs for a C3D10 solid block.
    struct C3D10Definition final : Element3DDefinition, std::enable_shared_from_this<C3D10Definition>
    {
        using Model = C3D10; ///< Model created by this definition.

        C3D10Parameters m_parameters; ///< Initial C3D10 inputs.

        using Element3DDefinition::Element3DDefinition;

        /// Creates the C3D10 solid block model and initializes its working parameters from the definition.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<BaseElement> create_component() const override;
    };

    /// Prepared integration data for C3D10.
    class C3D10Runtime final : public Element3DRuntime
    {
    public:
        using Model = C3D10; ///< Model preparing this snapshot.

        using Element3DRuntime::Element3DRuntime;
    };

    /// Isoparametric 10-node solid with the TorchFEA reference quadrature.
    class C3D10 final : public Element3D
    {
    public:
        using Model = C3D10; ///< Concrete model.
        using Definition = C3D10Definition; ///< Persistent inputs.
        using Parameters = C3D10Parameters; ///< Working inputs.
        using Runtime = C3D10Runtime; ///< Prepared snapshot.

        static constexpr int64_t m_num_nodes_per_elem = 10;  ///< Fixed nodes per solid element.
        static constexpr int64_t m_num_gaussian = 4;         ///< Fixed natural integration points.
        static constexpr int64_t m_num_surfaces = 4;         ///< Fixed number of Abaqus element faces.

        /// Element-local node indices on each face in Abaqus order.
        static const std::array<std::span<const int64_t>, m_num_surfaces> m_surface_nodes;

        /// Reads this block's element labels, connectivity and assigned material definition.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definiition; }

        /// Returns the empty parameter record used by this C3D10 solid block.
        ///
        /// @return A separate parameter record with no continuous fields.
        Parameters get_parameters() const { return this->m_parameters.clone(); }

        /// Accepts the empty input record for this C3D10 solid block without changing its topology.
        ///
        /// @param[in] p_parameters Empty parameter record for this component type.
        /// @throws c10::Error If the record does not match this model's Parameters type.
        void set_parameters(const ComponentParameters &p_parameters) override;

        /// Accesses the existing C3D10 solid block runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// Reads the prepared C3D10 solid block for the requested device without rebuilding it.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Keeps this device's C3D10 solid block runtime alive across later rebuilds.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        /// @throws std::out_of_range If this device has no prepared runtime.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Releases the solid and its material snapshots.
        void clear_runtimes() override
        {
            this->m_runtimes.clear();
            this->get_material().clear_runtimes();
        }

        /// Provides this solid type's original Abaqus face node ordering.
        ///
        /// @return Read-only local face-node views with static storage, including any midside nodes.
        std::span<const std::span<const int64_t>> get_surface_nodes() const override
        {
            return m_surface_nodes;
        }

        /// Registers the solid connectivity before computing material and integration data.
        ///
        /// @param[in] p_nodes Reference coordinates selecting the device.
        /// @param[in] p_offset First coordinate of the owner.
        /// @return Lightweight block shared with the part runtime.
        std::shared_ptr<BaseElementRuntime> create_runtime(const torch::Tensor &p_nodes,
                                                           int64_t p_offset) override
        {
            const auto runtime = std::make_shared<Runtime>(
                this->m_definiition, p_nodes.device(), p_offset, this->quadrature(),
                this->get_material().build_runtimes(p_nodes.device()));
            this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
            return runtime;
        }

        /// Provides the natural-coordinate integration rule for this solid type.
        ///
        /// @return Read-only natural shape derivatives [q,node,3] and weights [q].
        const SolidQuadrature &quadrature() const override;

    private:
        std::shared_ptr<const C3D10Definition> m_definiition; ///< Retained topology.
        C3D10Parameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<C3D10Runtime>> m_runtimes; ///< Snapshots by device.

        /// Retains the C3D10 solid block definition and initializes its working inputs.
        ///
        /// @param[in] p_definition Topology and initial inputs retained by this model.
        explicit C3D10(std::shared_ptr<const C3D10Definition> p_definition)
            : Element3D(*p_definition), m_definiition(std::move(p_definition)),
              m_parameters(this->m_definiition->m_parameters.detached()) {}

        friend struct C3D10Definition;
    };
}  // namespace torchfea
