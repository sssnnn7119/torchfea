#pragma once

#include "part/elements/dimension3/element_3d.h"

#include <array>
#include <cstdint>
#include <span>
#include <unordered_map>

namespace torchfea
{
    class C3D4;

    /// Continuous inputs of C3D4, currently empty.
    struct C3D4Parameters final : Element3DParameters
    {
        using Model = C3D4; ///< Model accepting these inputs.

        /// @return Independent working parameters.
        C3D4Parameters clone() const { return *this; }

        /// @return Independent initial parameters.
        C3D4Parameters detached() const { return *this; }
    };

    /// Connectivity and material inputs for a C3D4 solid block.
    struct C3D4Definition final : Element3DDefinition, std::enable_shared_from_this<C3D4Definition>
    {
        using Model = C3D4; ///< Model created by this definition.

        C3D4Parameters m_parameters; ///< Initial C3D4 inputs.

        using Element3DDefinition::Element3DDefinition;

        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<BaseElement> create_component() const override;
    };

    /// Prepared integration data for C3D4.
    class C3D4Runtime final : public Element3DRuntime
    {
    public:
        using Model = C3D4; ///< Model preparing this snapshot.

        using Element3DRuntime::Element3DRuntime;
    };

    /// Isoparametric 4-node solid with the TorchFEA reference quadrature.
    class C3D4 final : public Element3D
    {
    public:
        using Model = C3D4; ///< Concrete model.
        using Definition = C3D4Definition; ///< Persistent inputs.
        using Parameters = C3D4Parameters; ///< Working inputs.
        using Runtime = C3D4Runtime; ///< Prepared snapshot.

        static constexpr int64_t m_num_nodes_per_elem = 4;  ///< Fixed nodes per solid element.
        static constexpr int64_t m_num_gaussian = 1;        ///< Fixed natural integration points.
        static constexpr int64_t m_num_surfaces = 4;        ///< Fixed number of Abaqus element faces.

        /// Element-local node indices on each face in Abaqus order.
        static const std::array<std::span<const int64_t>, m_num_surfaces> m_surface_nodes;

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

        /// Provides this solid type's original Abaqus face node ordering.
        ///
        /// @return Read-only local face-node views with static storage, including any midside nodes.
        std::span<const std::span<const int64_t>> get_surface_nodes() const override
        {
            return m_surface_nodes;
        }

        /// @param[in] p_nodes Reference coordinates on the calculation device.
        /// @param[in] p_offset First coordinate of the owner.
        /// @return Prepared integration snapshot shared with the parent.
        std::shared_ptr<const BaseElementRuntime> build_runtimes(const torch::Tensor &p_nodes, int64_t p_offset) override
        {
            auto material = this->get_material().build_runtimes(p_nodes.device());
            const auto runtime = std::make_shared<Runtime>(
                this->get_definition(), this->quadrature(), p_nodes, p_offset, std::move(material));
            this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
            return runtime;
        }

        /// Provides the natural-coordinate integration rule for this solid type.
        ///
        /// @return Read-only natural shape derivatives [q,node,3] and weights [q].
        const SolidQuadrature &quadrature() const override;

    private:
        std::shared_ptr<const C3D4Definition> m_definiition; ///< Retained topology.
        C3D4Parameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<C3D4Runtime>> m_runtimes; ///< Snapshots by device.

        /// @param[in] p_definition Topology and initial inputs retained by this model.
        explicit C3D4(std::shared_ptr<const C3D4Definition> p_definition)
            : Element3D(*p_definition), m_definiition(std::move(p_definition)),
              m_parameters(this->m_definiition->m_parameters.detached()) {}

        /// @param[in] p_parameters Inputs supplied through a component reference.
        void set_parameters(const ComponentParameters &p_parameters) override;

        friend struct C3D4Definition;
    };
}  // namespace torchfea
