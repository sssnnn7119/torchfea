#pragma once

#include "model/loads/base.h"
#include "model/elements/dimension3/surfaces/base_surface.h"

#include <utility>

namespace torchfea
{
    /// Gaussian-pair penalty contact with bounded derivative batches.
    class ContactBase : public BaseLoad
    {
    public:
        /// Configures the contact search and penalty potential.
        ///
        /// @param[in] p_penalty_distance_f Exponential penalty amplitude.
        /// @param[in] p_penalty_factor_f Exponential penalty rate.
        /// @param[in] p_penalty_start_g Normal dot product at the start of the angular transition.
        /// @param[in] p_penalty_end_g Normal dot product at the end of the angular transition.
        /// @param[in] p_penalty_threshold_h Distance cutoff.
        /// @param[in] p_penalty_ratio_h Transition width as a fraction of the distance cutoff.
        /// @param[in] p_mesh_size Margin added to the search radius.
        /// @param[in] p_pair_batch_size Maximum element pairs per derivative batch.
        ContactBase(double p_penalty_distance_f = 1e-05, double p_penalty_factor_f = 40.0,
                    double p_penalty_start_g = -0.8, double p_penalty_end_g = -0.85,
                    double p_penalty_threshold_h = 1.5, double p_penalty_ratio_h = 0.9,
                    double p_mesh_size = 1.0, int64_t p_pair_batch_size = 256);

        /// Returns the Python class name for registration.
        ///
        /// @return Class name with static storage duration.
        std::string_view class_name() const noexcept override
        {
            return "ContactBase";
        }
        /// Reads the exponential penalty amplitude.
        ///
        /// @return Scalar view into the parameter vector.
        torch::Tensor penalty_distance_f() const;
        /// Updates the exponential penalty amplitude.
        ///
        /// @param[in] p_value New scalar parameter, preserving its autograd history.
        void penalty_distance_f(const torch::Tensor &p_value);
        /// Updates the exponential penalty amplitude.
        ///
        /// @param[in] p_value New scalar parameter.
        void penalty_distance_f(double p_value);
        /// Reads the exponential penalty rate.
        ///
        /// @return Scalar view into the parameter vector.
        torch::Tensor penalty_factor_f() const;
        /// Updates the exponential penalty rate.
        ///
        /// @param[in] p_value New scalar parameter, preserving its autograd history.
        void penalty_factor_f(const torch::Tensor &p_value);
        /// Updates the exponential penalty rate.
        ///
        /// @param[in] p_value New scalar parameter.
        void penalty_factor_f(double p_value);
        /// Reads the normal dot product at the start of the angular transition.
        ///
        /// @return Scalar view into the parameter vector.
        torch::Tensor penalty_start_g() const;
        /// Updates the normal dot product at the start of the angular transition.
        ///
        /// @param[in] p_value New scalar parameter, preserving its autograd history.
        void penalty_start_g(const torch::Tensor &p_value);
        /// Updates the normal dot product at the start of the angular transition.
        ///
        /// @param[in] p_value New scalar parameter.
        void penalty_start_g(double p_value);
        /// Reads the normal dot product at the end of the angular transition.
        ///
        /// @return Scalar view into the parameter vector.
        torch::Tensor penalty_end_g() const;
        /// Updates the normal dot product at the end of the angular transition.
        ///
        /// @param[in] p_value New scalar parameter, preserving its autograd history.
        void penalty_end_g(const torch::Tensor &p_value);
        /// Updates the normal dot product at the end of the angular transition.
        ///
        /// @param[in] p_value New scalar parameter.
        void penalty_end_g(double p_value);
        /// Reads the distance cutoff.
        ///
        /// @return Scalar view into the parameter vector.
        torch::Tensor penalty_threshold_h() const;
        /// Updates the distance cutoff.
        ///
        /// @param[in] p_value New scalar parameter, preserving its autograd history.
        void penalty_threshold_h(const torch::Tensor &p_value);
        /// Updates the distance cutoff.
        ///
        /// @param[in] p_value New scalar parameter.
        void penalty_threshold_h(double p_value);
        /// Reads the transition width as a fraction of the distance cutoff.
        ///
        /// @return Scalar view into the parameter vector.
        torch::Tensor penalty_ratio_h() const;
        /// Updates the transition width as a fraction of the distance cutoff.
        ///
        /// @param[in] p_value New scalar parameter, preserving its autograd history.
        void penalty_ratio_h(const torch::Tensor &p_value);
        /// Updates the transition width as a fraction of the distance cutoff.
        ///
        /// @param[in] p_value New scalar parameter.
        void penalty_ratio_h(double p_value);

        /// Detaches tensors retained by this load after differentiation.
        ///
        /// @param[in,out] p_graph Traversal tracking shared model objects.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

        /// Margin added to the search radius.
        double m_mesh_size;
        /// Maximum element pairs per derivative batch.
        int64_t m_pair_batch_size;
        /// Whether both surfaces belong to the same instance.
        bool m_is_self_contact = false;
        /// First surface quadrature and connectivity.
        std::shared_ptr<BaseSurface> m_surface_element1;
        /// Second surface quadrature and connectivity.
        std::shared_ptr<BaseSurface> m_surface_element2;
        /// Face set on the first instance.
        std::string m_surface_name1;
        /// Face set on the second instance.
        std::string m_surface_name2;
        /// First instance name.
        std::string m_instance_name1;
        /// Second instance name.
        std::string m_instance_name2;

    protected:
        /// Candidate element indices [2, count], refreshed for each configuration.
        mutable torch::Tensor m_point_pairs;

        /// Limits the quadrature pairs used by one energy or screening batch.
        ///
        /// @return Maximum element pairs in a value batch.
        int64_t _value_batch_size() const;
        /// Refreshes midpoint candidates for the current configuration.
        ///
        /// @param[in] p_surface_element1 First surface quadrature and connectivity.
        /// @param[in] p_surface_element2 Second surface quadrature and connectivity.
        /// @param[in] p_nodes1 Current nodes of the first instance [node, 3].
        /// @param[in] p_nodes2 Current nodes of the second instance [node, 3].
        /// @param[in] p_max_search_length_ratio Multiplier applied to the distance cutoff.
        virtual void _filter_point_pairs(const BaseSurface &p_surface_element1,
                                         const BaseSurface &p_surface_element2, const torch::Tensor &p_nodes1,
                                         const torch::Tensor &p_nodes2,
                                         double p_max_search_length_ratio = 1.5) const;

    private:
        /// Bounds the Cartesian product of quadrature points in each derivative batch.
        ///
        /// @return Maximum element pairs in a derivative batch.
        int64_t _batch_size() const;
        /// Updates the search and evaluates deformed coordinates.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order.
        /// @return Nodal coordinates of both instances.
        std::pair<torch::Tensor, torch::Tensor> _configuration(const std::vector<torch::Tensor> &p_RGC) const;
        /// Selects candidate pairs with active penalty.
        ///
        /// @param[in] p_y1 First deformed nodal coordinate block.
        /// @param[in] p_y2 Second deformed nodal coordinate block.
        /// @return Active element pairs [2, count].
        torch::Tensor _active_pairs(const torch::Tensor &p_y1, const torch::Tensor &p_y2) const;
        /// Evaluates the analytical penalty force and tangent for one batch.
        ///
        /// @param[in] p_y1 First deformed nodal coordinate block.
        /// @param[in] p_y2 Second deformed nodal coordinate block.
        /// @param[in] p_pairs Selected element pairs [2, count].
        /// @param[in] p_parameters Six penalty parameters in baseline order.
        /// @param[in] p_second_order Include the analytical tangent blocks.
        /// @return Two force blocks followed by three tangent blocks when requested.
        std::vector<torch::Tensor> _batch_values(const torch::Tensor &p_y1, const torch::Tensor &p_y2,
                                                 const torch::Tensor &p_pairs,
                                                 const torch::Tensor &p_parameters,
                                                 bool p_second_order) const;
        /// Evaluates the negative integrated penalty of one batch.
        ///
        /// @param[in] p_position1 First surface quadrature positions.
        /// @param[in] p_normal1 First surface unit normals.
        /// @param[in] p_position2 Second surface quadrature positions.
        /// @param[in] p_normal2 Second surface unit normals.
        /// @param[in] p_pairs Selected element pairs [2, count].
        /// @param[in] p_parameters Six penalty parameters in baseline order.
        /// @return Scalar load potential.
        torch::Tensor _energy_values(const torch::Tensor &p_position1, const torch::Tensor &p_normal1,
                                     const torch::Tensor &p_position2, const torch::Tensor &p_normal2,
                                     const torch::Tensor &p_pairs, const torch::Tensor &p_parameters) const;
        /// Checks whether batch activations must be recomputed during backward.
        ///
        /// @param[in] p_y1 First deformed nodal coordinate block.
        /// @param[in] p_y2 Second deformed nodal coordinate block.
        /// @return True when gradients are enabled and a contact input requires them.
        bool _requires_graph(const torch::Tensor &p_y1, const torch::Tensor &p_y2) const;
        /// Evaluates the global force entries and their displacement derivative.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order.
        /// @param[in] p_if_onlyforce Omit the tangent when true.
        /// @return Force indices and values, followed by tangent COO indices and values when requested.
        std::vector<torch::Tensor> _get_stiffness(const std::vector<torch::Tensor> &p_RGC,
                                                  bool p_if_onlyforce = false) const override;
        /// Evaluates the external potential contributed by this load.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order.
        /// @return Scalar potential in the assembly energy convention.
        torch::Tensor _get_potential_energy(const std::vector<torch::Tensor> &p_RGC) const override;
    };
} // namespace torchfea
