#pragma once

#include "assembly/loads/base.h"

#include <string>

namespace torchfea
{
    class SpringRpPoint;

    /// Axial spring from a reference point to a fixed position. Fields follow Jacobian column order.
    struct SpringRpPointParameters final : LoadParameters
    {
        using Model = SpringRpPoint; ///< Model accepting these targets.

        static constexpr std::string_view m_type = "SpringRpPoint"; ///< Stable load and work-condition type.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        /// Checks the flat work-condition vector in Jacobian column order.
        void check_values() const override { this->_check_values(4, true); }

        /// Create an empty record for deserialization.
        SpringRpPointParameters() = default;

        /// Define the spring in Jacobian order [k, L0, Px, Py, Pz].
        ///
        /// @param[in] p_k Scalar stiffness.
        /// @param[in] p_rest_length Relaxed length, or an undefined tensor to infer it from the geometry.
        /// @param[in] p_point Fixed global position [3].
        SpringRpPointParameters(const torch::Tensor &p_k, const torch::Tensor &p_rest_length,
                                const torch::Tensor &p_point)
        {
            if (p_rest_length.defined())
            {
                this->_pack({{p_k, 1}, {p_rest_length, 1}, {p_point, 3}});
            }
            else
            {
                this->_pack({{p_k, 1}, {p_point, 3}});
            }
        }

        /// @return Independent stiffness scalar.
        torch::Tensor get_k() const { return this->_get_field(0, 1); }

        /// @param[in] p_k New stiffness.
        void set_k(const torch::Tensor &p_k) { this->_set_field(0, 1, p_k, 4); }

        /// @return Independent rest length scalar or an undefined tensor for an inferred length.
        torch::Tensor get_rest_length() const
        {
            return this->m_values.numel() == 5 ? this->_get_field(1, 1) : torch::Tensor{};
        }

        /// @param[in] p_rest_length New rest length or an undefined tensor to infer it from the geometry.
        void set_rest_length(const torch::Tensor &p_rest_length);

        /// @return Independent point vector [3].
        torch::Tensor get_point() const { return this->_get_field(this->m_values.numel() == 5 ? 2 : 1, 3); }

        /// @param[in] p_point New point.
        void set_point(const torch::Tensor &p_point)
        {
            this->_set_field(this->m_values.numel() == 5 ? 2 : 1, 3, p_point, 4);
        }

        /// @param[in] p_device Destination device, CPU for result snapshots.
        /// @return Independent targets detached from the input graph.
        std::shared_ptr<const LoadParameters> detached_copy(torch::Device p_device = torch::kCPU) const override
        {
            return this->_detached_copy<SpringRpPointParameters>(p_device);
        }

        /// @return Independent parameters retaining the input graph.
        SpringRpPointParameters clone() const { return *this; }
    };

    /// Axial spring from a reference point to a fixed position.
    struct SpringRpPointDefinition final : LoadDefinition, std::enable_shared_from_this<SpringRpPointDefinition>
    {
        using Model = SpringRpPoint;                ///< Model created by this definition.
        using Parameters = SpringRpPointParameters; ///< Parameters supplied by a work condition.

        static constexpr std::string_view m_type = Parameters::m_type; ///< Stable archive type name.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        std::string m_rp_name; ///< Reference point name.

        /// Selects the moving end of a spring whose fixed anchor is supplied by the work condition.
        ///
        /// @param[in] p_rp_name Reference point name.
        explicit SpringRpPointDefinition(std::string p_rp_name) { this->m_rp_name = std::move(p_rp_name); }

        /// @return Independent SpringRpPointDefinition snapshot.
        std::shared_ptr<const LoadDefinition> clone() const override
        {
            return std::make_shared<SpringRpPointDefinition>(*this);
        }

        /// Writes the fields of SpringRpPointDefinition.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(archive::Writer &p_out) const override;

        /// Restores SpringRpPointDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned after the type tag.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const LoadDefinition> read_fields(archive::Reader &p_in);

    private:
        /// @return Model sharing this frozen snapshot.
        std::shared_ptr<BaseLoad> _create_component() const override;
    };

    /// Axial spring from a reference point to a fixed position.
    class SpringRpPoint final : public BaseLoad
    {
    public:
        using Model = SpringRpPoint;                ///< Concrete model.
        using Definition = SpringRpPointDefinition; ///< Persistent inputs.
        using Parameters = Definition::Parameters;  ///< Work-condition parameters.

        /// Shares immutable model inputs and transfers prepared tensors to the selected device.
        /// @param[in] p_device Target calculation device.
        /// @return Local component with independent writable state.
        std::shared_ptr<BaseLoad> shallow_copy(torch::Device p_device) const override;

        /// Activates the moving endpoint's three translations. The fixed endpoint owns no coordinates.
        ///
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(std::span<uint8_t> p_mask) const override;

        /// Reads the anchored spring target selection independently of the active work condition.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definition; }

        /// Prepares this load for one trial increment.
        /// @param[in] p_start Parent targets, null at a root.
        /// @param[in] p_target Absolute targets for this step.
        /// @param[in] p_alpha Progress from parent to target.
        /// @return Independent parameters for the current work condition.
        std::shared_ptr<LoadParameters> interpolate_parameters(const LoadParameters *p_start,
                                                               const LoadParameters &p_target,
                                                               double p_alpha) const override;

        /// Computes the negative elastic energy from the current distance to the fixed anchor.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return Scalar load contribution subtracted from the internal energy.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Computes the axial reaction on the moving reference point toward or away from the anchor.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return External force on the selected coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override
        {
            return this->_evaluate(p_rgc, false).m_force;
        }

        /// Linearizes the endpoint force with respect to its three translations while holding the anchor fixed.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return Full force entries and their COO derivative with respect to RGC.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override
        {
            return this->_evaluate(p_rgc, true);
        }

        /// Caches the moving endpoint's position and its three translation rows.
        void prepare() override;

    private:
        /// Derives an omitted rest length from geometry on the current computation graph.
        /// @param[in] p_values Independent parameters of the active work condition.
        /// @return Specified or geometry-dependent rest length.
        torch::Tensor _rest_length(const torch::Tensor &p_values) const;

        torch::Tensor m_force_indices;   ///< Active full coordinates.
        torch::Tensor m_reference;       ///< Reference point location.
        torch::Tensor m_tangent_indices; ///< Cartesian product of active coordinates.

        std::shared_ptr<const SpringRpPointDefinition> m_definition; ///< Retained topology.

        /// Retains the anchored spring selection until work conditions provide the numerical targets.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit SpringRpPoint(std::shared_ptr<const SpringRpPointDefinition> p_definition)
            : m_definition(std::move(p_definition))
        {
        }

        /// Computes the current vector from the displaced reference point to the fixed anchor.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return Current vector from the first endpoint to the second.
        torch::Tensor _separation(const torch::Tensor &p_rgc) const;

        /// Resolves the axial spring force at the moving endpoint and optionally its displacement derivative.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @param[in] p_tangent Whether to assemble the consistent derivative.
        /// @return Axial force and optional geometric stiffness.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent) const;

        friend struct SpringRpPointDefinition;
    };
} // namespace torchfea
