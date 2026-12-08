#pragma once

#include "model/loads/contact_base.h"

namespace torchfea
{
    /// Self-contact with the initial normal exclusion rule.
    class ContactSelf : public ContactBase
    {
    public:
        /// Configures the contact search and penalty potential.
        ///
        /// @param[in] p_instance_name Instance containing the self-contact faces.
        /// @param[in] p_surface_name Face set tested against itself.
        /// @param[in] p_ignore_min_normal Lower initial normal-exclusion threshold.
        /// @param[in] p_ignore_max_normal Upper initial normal-exclusion threshold.
        /// @param[in] p_initial_detact_ratio Initial midpoint search radius multiplier.
        /// @param[in] p_penalty_distance_f Exponential penalty amplitude.
        /// @param[in] p_penalty_factor_f Exponential penalty rate.
        /// @param[in] p_penalty_start_g Normal dot product at the start of the angular transition.
        /// @param[in] p_penalty_end_g Normal dot product at the end of the angular transition.
        /// @param[in] p_penalty_threshold_h Distance cutoff.
        /// @param[in] p_penalty_ratio_h Transition width as a fraction of the distance cutoff.
        /// @param[in] p_mesh_size Margin added to the search radius.
        /// @param[in] p_pair_batch_size Maximum element pairs per derivative batch.
        ContactSelf(std::string p_instance_name, std::string p_surface_name, double p_ignore_min_normal = 0.5,
                    double p_ignore_max_normal = 1.5, double p_initial_detact_ratio = 1.5,
                    double p_penalty_distance_f = 1e-05, double p_penalty_factor_f = 40.0,
                    double p_penalty_start_g = -0.8, double p_penalty_end_g = -0.85,
                    double p_penalty_threshold_h = 1.5, double p_penalty_ratio_h = 0.9,
                    double p_mesh_size = 1.0, int64_t p_pair_batch_size = 256);

        /// Returns the Python class name for registration.
        ///
        /// @return Class name with static storage duration.
        std::string_view class_name() const noexcept override
        {
            return "ContactSelf";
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
        /// Detaches tensors retained by this load after differentiation.
        ///
        /// @param[in,out] p_graph Traversal tracking shared model objects.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

        /// Face set tested against itself.
        std::string m_surface_name;
        /// Instance containing the self-contact faces.
        std::string m_instance_name;
        /// Shared surface block for both sides.
        std::shared_ptr<BaseSurface> m_surface_element;

    private:
        friend class Serializable;
        /// Lower initial normal-exclusion threshold.
        double m_ignore_min_normal;
        /// Upper initial normal-exclusion threshold.
        double m_ignore_max_normal;
        /// Initial midpoint search radius multiplier.
        double m_initial_detact_ratio;
        /// Refreshes midpoint candidates for the current configuration.
        ///
        /// @param[in] p_surface_element1 First surface quadrature and connectivity.
        /// @param[in] p_surface_element2 Second surface quadrature and connectivity.
        /// @param[in] p_nodes1 Current nodes of the first instance [node, 3].
        /// @param[in] p_nodes2 Current nodes of the second instance [node, 3].
        /// @param[in] p_max_search_length_ratio Multiplier applied to the distance cutoff.
        void _filter_point_pairs(const BaseSurface &p_surface_element1, const BaseSurface &p_surface_element2,
                                 const torch::Tensor &p_nodes1, const torch::Tensor &p_nodes2 = {},
                                 double p_max_search_length_ratio = 1.5) const override;
    };
} // namespace torchfea
