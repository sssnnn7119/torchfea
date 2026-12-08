#pragma once

#include "model/loads/contact_base.h"

namespace torchfea
{
    /// Penalty contact between two named instance surfaces.
    class Contact : public ContactBase
    {
    public:
        /// Configures the contact search and penalty potential.
        ///
        /// @param[in] p_instance_name1 First instance name.
        /// @param[in] p_instance_name2 Second instance name.
        /// @param[in] p_surface_name1 Face set on the first instance.
        /// @param[in] p_surface_name2 Face set on the second instance.
        /// @param[in] p_penalty_distance_f Exponential penalty amplitude.
        /// @param[in] p_penalty_factor_f Exponential penalty rate.
        /// @param[in] p_penalty_start_g Normal dot product at the start of the angular transition.
        /// @param[in] p_penalty_end_g Normal dot product at the end of the angular transition.
        /// @param[in] p_penalty_threshold_h Distance cutoff.
        /// @param[in] p_penalty_ratio_h Transition width as a fraction of the distance cutoff.
        /// @param[in] p_mesh_size Margin added to the search radius.
        /// @param[in] p_pair_batch_size Maximum element pairs per derivative batch.
        Contact(std::string p_instance_name1, std::string p_instance_name2, std::string p_surface_name1,
                std::string p_surface_name2, double p_penalty_distance_f = 1e-05,
                double p_penalty_factor_f = 40.0, double p_penalty_start_g = -0.4,
                double p_penalty_end_g = -0.85, double p_penalty_threshold_h = 1.5,
                double p_penalty_ratio_h = 0.9, double p_mesh_size = 1.0, int64_t p_pair_batch_size = 256);

        /// Returns the Python class name for registration.
        ///
        /// @return Class name with static storage duration.
        std::string_view class_name() const noexcept override
        {
            return "Contact";
        }

        /// Resolves model references and prepares global coordinate indices.
        ///
        /// @param[in] p_assembly Parent assembly with the full coordinate layout.
        void initialize(Assembly &p_assembly) override;
        /// Marks the components used by this load.
        ///
        /// @param[in,out] p_RGC_remain_index Per-object Boolean masks in full coordinate order.
        /// @return The same masks with the required components enabled.
        std::vector<torch::Tensor> &set_required_DoFs(
            std::vector<torch::Tensor> &p_RGC_remain_index) const override;
    };
} // namespace torchfea
