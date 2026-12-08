#pragma once

#include "model/loads/base.h"

#include <optional>

namespace torchfea
{
    /// Axial spring joining a translating reference point to a fixed global position.
    class Spring_RP_Point : public BaseLoad
    {
    public:
        /// Creates a spring attached to a fixed point.
        ///
        /// @param[in] p_rp_name Name of the moving reference point.
        /// @param[in] p_point Fixed global Cartesian coordinates [3].
        /// @param[in] p_k Axial stiffness in force per unit length.
        /// @param[in] p_rest_length Unstretched length. Omission uses the initial separation.
        Spring_RP_Point(std::string p_rp_name, const std::vector<double> &p_point, double p_k,
                        std::optional<double> p_rest_length = {});

        /// Returns the Python class name for registration.
        ///
        /// @return Class name with static storage duration.
        std::string_view class_name() const noexcept override
        {
            return "Spring_RP_Point";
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

        /// Moving reference point name.
        std::string m_rp_name;
        /// Fixed Cartesian coordinates [3].
        torch::Tensor m_point;
        /// Scalar axial stiffness.
        torch::Tensor m_k;
        /// Scalar unstretched length, undefined until inferred or supplied.
        torch::Tensor m_rest_length;

    private:
        /// Full coordinate block index, or -1 before binding.
        int64_t m_rp_index = -1;
        /// Three global translation indices in xyz order.
        torch::Tensor m_idx_tr;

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
