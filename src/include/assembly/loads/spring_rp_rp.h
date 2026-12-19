#pragma once

#include "assembly/loads/base.h"

#include <string>

namespace torchfea
{
    class SpringRpRp;

    /// Axial spring between two reference points. Fields follow Jacobian column order.
    struct SpringRpRpParameters final : LoadParameters
    {
        using Model = SpringRpRp; ///< Model accepting these targets.

        static constexpr std::string_view m_type = "SpringRpRp"; ///< Stable load and work-condition type.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        /// Checks the flat work-condition vector in Jacobian column order.
        void check_values() const override { this->_check_values(1, true); }

        /// Sets the axial stiffness and optional unloaded distance between the moving endpoints.
        ///
        /// @param[in] p_k Scalar stiffness.
        /// @param[in] p_rest_length Unloaded length. Omit it or use a negative value for the initial separation.
        explicit SpringRpRpParameters(const torch::Tensor &p_k = {}, const torch::Tensor &p_rest_length = {})
        {
            this->_pack({{p_k, 1}, {p_rest_length, 1}}, true);
        }

        /// @return Independent stiffness scalar.
        torch::Tensor get_k() const { return this->_get_field(0, 1); }

        /// @param[in] p_k New stiffness.
        void set_k(const torch::Tensor &p_k) { this->_set_field(0, 1, p_k, 1); }

        /// @return Independent rest length scalar or an undefined tensor for an inferred length.
        torch::Tensor get_rest_length() const { return this->_get_field(1, 1); }

        /// @param[in] p_rest_length New rest length or an undefined tensor to infer it from the geometry.
        void set_rest_length(const torch::Tensor &p_rest_length) { this->_set_field(1, 1, p_rest_length, 1); }

        /// @param[in] p_device Destination device, CPU for result snapshots.
        /// @return Independent targets detached from the input graph.
        std::shared_ptr<const LoadParameters> detached_copy(torch::Device p_device = torch::kCPU) const override
        {
            return this->_detached_copy<SpringRpRpParameters>(p_device);
        }

        /// @return Independent parameters retaining the input graph.
        SpringRpRpParameters clone() const { return *this; }
    };

    /// Axial spring between two reference points.
    struct SpringRpRpDefinition final : LoadDefinition, std::enable_shared_from_this<SpringRpRpDefinition>
    {
        using Model = SpringRpRp;                ///< Model created by this definition.
        using Parameters = SpringRpRpParameters; ///< Parameters supplied by a work condition.

        static constexpr std::string_view m_type = Parameters::m_type; ///< Stable archive type name.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        std::string m_rp_name1; ///< First reference point.
        std::string m_rp_name2; ///< Second reference point.

        /// Connects two moving reference points with an axial spring.
        ///
        /// @param[in] p_rp_name1 First reference point.
        /// @param[in] p_rp_name2 Second reference point.
        explicit SpringRpRpDefinition(std::string p_rp_name1, std::string p_rp_name2)
        {
            this->m_rp_name1 = std::move(p_rp_name1);
            this->m_rp_name2 = std::move(p_rp_name2);
        }

        /// @return Independent SpringRpRpDefinition snapshot.
        std::shared_ptr<const LoadDefinition> clone() const override
        {
            return std::make_shared<SpringRpRpDefinition>(*this);
        }

        /// Writes the fields of SpringRpRpDefinition.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(archive::Writer &p_out) const override;

        /// Restores SpringRpRpDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned after the type tag.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const LoadDefinition> read_fields(archive::Reader &p_in);

    private:
        /// @return Model sharing this frozen snapshot.
        std::shared_ptr<BaseLoad> _create_component() const override;
    };

    /// Axial spring between two reference points.
    class SpringRpRp final : public BaseLoad
    {
    public:
        using Model = SpringRpRp;                  ///< Concrete model.
        using Definition = SpringRpRpDefinition;   ///< Persistent inputs.
        using Parameters = Definition::Parameters; ///< Work-condition parameters.

        /// Shares immutable model inputs and transfers prepared tensors to the selected device.
        /// @param[in] p_device Target calculation device.
        /// @return Local component with independent writable state.
        std::shared_ptr<BaseLoad> shallow_copy(torch::Device p_device) const override;

        /// Activates the translations of both spring endpoints without activating their rotations.
        ///
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(std::span<uint8_t> p_mask) const override;

        /// Reads the two-point spring target selection independently of the active work condition.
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

        /// Computes the negative elastic energy from the current distance between the two reference points.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return Scalar load contribution subtracted from the internal energy.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Applies equal and opposite axial reactions to the two displaced endpoints.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return External force on the selected coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override
        {
            return this->_evaluate(p_rgc, false).m_force;
        }

        /// Linearizes both endpoint forces with respect to all six translations, including the change in spring
        /// direction.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return Full force entries and their COO derivative with respect to RGC.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override
        {
            return this->_evaluate(p_rgc, true);
        }

        /// Caches the reference separation and the six translation rows for the spring pair.
        void prepare() override;

    private:
        /// Derives an omitted rest length from geometry on the current computation graph.
        /// @param[in] p_values Independent parameters of the active work condition.
        /// @return Specified or geometry-dependent rest length.
        torch::Tensor _rest_length(const torch::Tensor &p_values) const;

        torch::Tensor m_force_indices;   ///< Active full coordinates.
        torch::Tensor m_reference;       ///< Reference separation.
        torch::Tensor m_tangent_indices; ///< Cartesian product of active coordinates.

        std::shared_ptr<const SpringRpRpDefinition> m_definition; ///< Retained topology.

        /// Retains the two-point spring selection until work conditions provide the numerical targets.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit SpringRpRp(std::shared_ptr<const SpringRpRpDefinition> p_definition)
            : m_definition(std::move(p_definition))
        {
        }

        /// Computes the current vector from the first moving endpoint to the second.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return Current vector from the first endpoint to the second.
        torch::Tensor _separation(const torch::Tensor &p_rgc) const;

        /// Forms equal and opposite endpoint forces and, on request, the coupled two-endpoint tangent.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @param[in] p_tangent Whether to assemble the consistent derivative.
        /// @return Axial force and optional geometric stiffness.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent) const;

        friend struct SpringRpRpDefinition;
    };
} // namespace torchfea
