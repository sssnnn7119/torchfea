#pragma once

#include "model/loads/base.h"

#include <optional>

namespace torchfea
{
    /// Axial spring connecting the translations of two reference points.
    class Spring_RP_RP : public BaseLoad
    {
    public:
        /// Creates an axial spring between two reference points.
        ///
        /// @param[in] p_rp_name1 First reference point name.
        /// @param[in] p_rp_name2 Second reference point name.
        /// @param[in] p_k Axial stiffness in force per unit length.
        /// @param[in] p_rest_length Unstretched length. Omission selects the reference separation.
        Spring_RP_RP(std::string p_rp_name1, std::string p_rp_name2, double p_k,
                     std::optional<double> p_rest_length = {});

        /// Returns the Python class name for registration.
        ///
        /// @return Class name with static storage duration.
        std::string_view class_name() const noexcept override
        {
            return "Spring_RP_RP";
        }
        /// Reads axial stiffness.
        ///
        /// @return View of the stored axial stiffness.
        torch::Tensor k() const;
        /// Updates axial stiffness.
        ///
        /// @param[in] p_value New axial stiffness.
        void k(const torch::Tensor &p_value);
        /// Sets the axial stiffness from a scalar.
        ///
        /// @param[in] p_value New axial stiffness.
        void k(double p_value);
        /// Reads unstretched length.
        ///
        /// @return View of the stored unstretched length.
        torch::Tensor rest_length() const;
        /// Updates the unstretched length used by the next force, tangent and energy evaluation.
        ///
        /// @param[in] p_value New unstretched length.
        void rest_length(const torch::Tensor &p_value);
        /// Sets the unstretched length from a scalar.
        ///
        /// @param[in] p_value New unstretched length.
        void rest_length(double p_value);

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

        /// First reference point name.
        std::string m_rp_name1;
        /// Second reference point name.
        std::string m_rp_name2;

    private:
        /// Full coordinate block index, or -1 before binding.
        int64_t m_rp_index1 = -1;
        /// Full coordinate block index, or -1 before binding.
        int64_t m_rp_index2 = -1;
        /// Three global translation indices in xyz order.
        torch::Tensor m_idx_tr1;
        /// Three global translation indices in xyz order.
        torch::Tensor m_idx_tr2;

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
