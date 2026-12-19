#pragma once

#include "assembly/loads/base.h"
#include "part/surface/base_surface.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace torchfea
{
    class Pressure;

    /// Uniform follower pressure.
    struct PressureParameters final : LoadParameters
    {
        using Model = Pressure; ///< Model accepting these inputs.

        static constexpr std::string_view m_type = "Pressure"; ///< Stable load and work-condition type.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        /// Checks the flat work-condition vector in Jacobian column order.
        void check_values() const override { this->_check_values(1); }

        /// Copies the optional pressure magnitude into isolated storage.
        ///
        /// @param[in] p_pressure Scalar pressure tensor.
        explicit PressureParameters(const torch::Tensor &p_pressure = {}) { this->_pack({{p_pressure, 1}}); }

        /// @return Independent pressure scalar.
        torch::Tensor get_pressure() const { return this->_get_field(0, 1); }

        /// @param[in] p_pressure New pressure.
        void set_pressure(const torch::Tensor &p_pressure) { this->_set_field(0, 1, p_pressure, 1); }

        /// @param[in] p_device Destination device, CPU for result snapshots.
        /// @return Independent targets detached from the input graph.
        std::shared_ptr<const LoadParameters> detached_copy(torch::Device p_device = torch::kCPU) const override
        {
            return this->_detached_copy<PressureParameters>(p_device);
        }

        /// @return Independent parameters retaining the input graph.
        PressureParameters clone() const { return *this; }
    };

    /// Selects an oriented surface of an instance.
    struct PressureDefinition final : LoadDefinition, std::enable_shared_from_this<PressureDefinition>
    {
        using Model = Pressure;                ///< Model created by this definition.
        using Parameters = PressureParameters; ///< Parameters supplied by a work condition.

        static constexpr std::string_view m_type = Parameters::m_type; ///< Stable archive type name.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        std::string m_instance_name; ///< Target instance.
        std::string m_surface_name;  ///< Face set on its part.

        /// Selects an element-based surface for a pressure load.
        ///
        /// @param[in] p_instance_name Registered instance.
        /// @param[in] p_surface_name Registered element-label groups and Abaqus face numbers.
        PressureDefinition(std::string p_instance_name, std::string p_surface_name)
            : m_instance_name(std::move(p_instance_name)), m_surface_name(std::move(p_surface_name))
        {
        }

        /// @return Independent PressureDefinition snapshot.
        std::shared_ptr<const LoadDefinition> clone() const override
        {
            return std::make_shared<PressureDefinition>(*this);
        }

        /// Writes the fields of PressureDefinition.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(archive::Writer &p_out) const override;

        /// Restores PressureDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned after the type tag.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const LoadDefinition> read_fields(archive::Reader &p_in);

    private:
        /// @return Model sharing this frozen snapshot.
        std::shared_ptr<BaseLoad> _create_component() const override;
    };

    /// Pressure applied to an oriented instance surface during assembly.
    class Pressure final : public BaseLoad
    {
    public:
        using Model = Pressure;                    ///< Concrete model.
        using Definition = PressureDefinition;     ///< Persistent inputs.
        using Parameters = Definition::Parameters; ///< Work-condition parameters.

        /// Shares immutable model inputs and transfers prepared tensors to the selected device.
        /// @param[in] p_device Target calculation device.
        /// @return Local component with independent writable state.
        std::shared_ptr<BaseLoad> shallow_copy(torch::Device p_device) const override;

        /// Prepares placed nodes and coalesced force and tangent indices on CPU.
        void prepare() override;

        /// Activates the three translations of every node on the loaded instance surface.
        ///
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(std::span<uint8_t> p_mask) const override;

        /// Reads the follower pressure target selection independently of the active work condition.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definition; }

        /// Retains the shared part surface blocks selected by this pressure component.
        ///
        /// @return Read-only T3, T6, Q4 or Q8 blocks in the owning assembly.
        std::vector<std::shared_ptr<const BaseSurface>> get_surfaces() const;

        /// Multiplies the oriented volume integral of the deformed surface by negative pressure.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the calculation device, float64.
        /// @return Scalar component potential energy retaining its design-input graph.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Integrates follower pressure on the current surface and sums contributions at shared nodes.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the calculation device, float64.
        /// @return Unassembled force indices and values in full coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override
        {
            return this->_evaluate(p_rgc, false).m_force;
        }

        /// Differentiates the pressure forces with respect to the current surface coordinates.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the calculation device, float64.
        /// @return Force entries and COO tangent coefficients from the same configuration.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override
        {
            return this->_evaluate(p_rgc, true);
        }

        /// Prepares this load for one trial increment.
        /// @param[in] p_start Parent targets, null at a root.
        /// @param[in] p_target Absolute targets for this step.
        /// @param[in] p_alpha Progress from parent to target.
        /// @return Independent parameters for the current work condition.
        std::shared_ptr<LoadParameters> interpolate_parameters(const LoadParameters *p_start,
                                                               const LoadParameters &p_target,
                                                               double p_alpha) const override;

    private:
        std::vector<std::weak_ptr<const BaseSurface>> m_surfaces; ///< Loaded face groups.
        torch::Tensor m_reference;             ///< Placed reference coordinates of distinct loaded nodes [node,3].
        torch::Tensor m_force_indices;         ///< Full coordinates of distinct loaded nodes.
        torch::Tensor m_index_force_coalesce;  ///< Local [face,a] to loaded node across all face groups.
        torch::Tensor m_tangent_indices;       ///< One 3x3 COO block per loaded node pair.
        torch::Tensor m_index_matrix_coalesce; ///< Local [face,a,b] to unique node-pair block.

        std::shared_ptr<const PressureDefinition> m_definition; ///< Retained topology.

        /// Retains the follower pressure selection until work conditions provide the numerical targets.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit Pressure(std::shared_ptr<const PressureDefinition> p_definition)
            : m_definition(std::move(p_definition))
        {
        }

        /// Evaluates the current position and two surface tangents at each quadrature point.
        /// @param[in] p_rgc Flat full displacements on the calculation device.
        /// @return Face groups paired with their frames [q,face,3,xyz] in assembly order.
        std::vector<std::pair<std::shared_ptr<const BaseSurface>, torch::Tensor>> _frames(
            const torch::Tensor &p_rgc) const;

        /// Integrates the original surface-volume derivatives for all selected face groups.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the calculation device, float64.
        /// @param[in] p_tangent Whether to include the consistent tangent coefficients.
        /// @return Unassembled force and optional tangent in full coordinates, retaining input graphs.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent) const;

        /// Links the face groups owned by the selected part in this assembly.
        /// @param[in] p_parent Assembly containing the target instance.
        void bind_parent(std::weak_ptr<const Assembly> p_parent) override;

        friend struct PressureDefinition;
    };
} // namespace torchfea
