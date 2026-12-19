#pragma once

#include "assembly/loads/contact_base.h"

#include <string>

namespace torchfea
{
    class ContactSelf;

    /// Self-contact excluding initially adjacent faces. Fields follow Jacobian column order.
    struct ContactSelfParameters final : ContactBaseParameters
    {
        using Model = ContactSelf; ///< Model accepting these targets.

        static constexpr std::string_view m_type = "ContactSelf"; ///< Stable load and work-condition type.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        /// Checks the flat work-condition vector in Jacobian column order.
        void check_values() const override { this->_check_values(6); }

        /// Sets the repulsion and cutoff laws for pairs on the same surface.
        ///
        /// @param[in] p_penalty_distance_f Distance scale of repulsion.
        /// @param[in] p_penalty_factor_f Exponent of repulsion.
        /// @param[in] p_penalty_start_g Normal alignment transition start.
        /// @param[in] p_penalty_end_g Normal alignment transition end.
        /// @param[in] p_penalty_threshold_h Interaction cutoff distance.
        /// @param[in] p_penalty_ratio_h Relative distance transition width.
        explicit ContactSelfParameters(const torch::Tensor &p_penalty_distance_f = torch::tensor(1e-5, torch::kDouble),
                                       const torch::Tensor &p_penalty_factor_f = torch::tensor(40., torch::kDouble),
                                       const torch::Tensor &p_penalty_start_g = torch::tensor(-.8, torch::kDouble),
                                       const torch::Tensor &p_penalty_end_g = torch::tensor(-.85, torch::kDouble),
                                       const torch::Tensor &p_penalty_threshold_h = torch::tensor(1.5, torch::kDouble),
                                       const torch::Tensor &p_penalty_ratio_h = torch::tensor(.9, torch::kDouble))
        {
            this->_pack({{p_penalty_distance_f, 1},
                         {p_penalty_factor_f, 1},
                         {p_penalty_start_g, 1},
                         {p_penalty_end_g, 1},
                         {p_penalty_threshold_h, 1},
                         {p_penalty_ratio_h, 1}});
        }

        /// @param[in] p_device Destination device, CPU for result snapshots.
        /// @return Independent targets detached from the input graph.
        std::shared_ptr<const LoadParameters> detached_copy(torch::Device p_device = torch::kCPU) const override
        {
            return this->_detached_copy<ContactSelfParameters>(p_device);
        }

        /// @return Independent parameters retaining the input graph.
        ContactSelfParameters clone() const { return *this; }
    };

    /// Self-contact excluding initially adjacent faces.
    struct ContactSelfDefinition final : ContactBaseDefinition, std::enable_shared_from_this<ContactSelfDefinition>
    {
        using Model = ContactSelf;                ///< Model created by this definition.
        using Parameters = ContactSelfParameters; ///< Parameters supplied by a work condition.

        static constexpr std::string_view m_type = Parameters::m_type; ///< Stable archive type name.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        std::string m_instance_name;   ///< Instance name.
        std::string m_surface_name;    ///< Named part surface.
        double m_ignore_min_normal;    ///< Lower initial normal separation cutoff.
        double m_ignore_max_normal;    ///< Upper initial normal separation cutoff.
        double m_initial_detect_ratio; ///< Self-contact search distance multiplier.

        /// Selects one surface and the rules for excluding initially adjacent faces.
        ///
        /// @param[in] p_instance_name Instance name.
        /// @param[in] p_surface_name Named part surface.
        /// @param[in] p_ignore_min_normal Lower initial normal separation cutoff.
        /// @param[in] p_ignore_max_normal Upper initial normal separation cutoff.
        /// @param[in] p_initial_detect_ratio Self-contact search distance multiplier.
        /// @param[in] p_mesh_size Search radius padding.
        /// @param[in] p_pair_batch_size Maximum active pairs per batch.
        explicit ContactSelfDefinition(std::string p_instance_name, std::string p_surface_name,
                                       double p_ignore_min_normal = .5, double p_ignore_max_normal = 1.5,
                                       double p_initial_detect_ratio = 1.5, double p_mesh_size = 1.,
                                       int64_t p_pair_batch_size = 256)
        {
            this->m_instance_name = std::move(p_instance_name);
            this->m_surface_name = std::move(p_surface_name);
            this->m_ignore_min_normal = p_ignore_min_normal;
            this->m_ignore_max_normal = p_ignore_max_normal;
            this->m_initial_detect_ratio = p_initial_detect_ratio;
            this->m_mesh_size = p_mesh_size;
            this->m_pair_batch_size = p_pair_batch_size;
        }

        /// @return Independent ContactSelfDefinition snapshot.
        std::shared_ptr<const LoadDefinition> clone() const override
        {
            return std::make_shared<ContactSelfDefinition>(*this);
        }

        /// Writes the fields of ContactSelfDefinition.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(archive::Writer &p_out) const override;

        /// Restores ContactSelfDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned after the type tag.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const LoadDefinition> read_fields(archive::Reader &p_in);

    private:
        /// @return Model sharing this frozen snapshot.
        std::shared_ptr<BaseLoad> _create_component() const override;
    };

    /// Self-contact excluding initially adjacent faces.
    class ContactSelf final : public ContactBase
    {
    public:
        using Model = ContactSelf;                 ///< Concrete model.
        using Definition = ContactSelfDefinition;  ///< Persistent inputs.
        using Parameters = Definition::Parameters; ///< Work-condition parameters.

        /// Shares immutable model inputs and transfers prepared tensors to the selected device.
        /// @param[in] p_device Target calculation device.
        /// @return Local component with independent writable state.
        std::shared_ptr<BaseLoad> shallow_copy(torch::Device p_device) const override;

        /// Prepares this load for one trial increment.
        /// @param[in] p_start Parent targets, null at a root.
        /// @param[in] p_target Absolute targets for this step.
        /// @param[in] p_alpha Progress from parent to target.
        /// @return Independent parameters for the current work condition.
        std::shared_ptr<LoadParameters> interpolate_parameters(const LoadParameters *p_start,
                                                               const LoadParameters &p_target,
                                                               double p_alpha) const override;

        /// Activates translations on the entire self-contact surface, independently of the current contact pairs.
        ///
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(std::span<uint8_t> p_mask) const override;

        /// Prepares the contact geometry after instance placement and numbering on CPU.
        void prepare() override;

        /// Reads the self-contact target selection independently of the active work condition.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definition; }

    private:
        std::shared_ptr<const ContactSelfDefinition> m_definition; ///< Retained topology.

        /// Retains the self-contact selection until work conditions provide the numerical targets.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit ContactSelf(std::shared_ptr<const ContactSelfDefinition> p_definition)
            : m_definition(std::move(p_definition))
        {
        }

        /// Links the contact faces to the selected parts of this assembly.
        /// @param[in] p_parent Assembly containing the contact selections.
        void bind_parent(std::weak_ptr<const Assembly> p_parent) override;

        friend struct ContactSelfDefinition;
    };
} // namespace torchfea
