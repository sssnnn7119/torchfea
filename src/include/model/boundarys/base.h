#pragma once

#include "model/obj_base.h"

namespace torchfea
{
    /// Base for boundary conditions that eliminate prescribed degrees of freedom.
    class BaseBoundary : public BaseObj
    {
      public:
        /// Reports the Python class name used for automatic registry keys.
        ///
        /// @return Original class name, with static storage duration.
        std::string_view class_name() const noexcept override
        {
            return "BaseBoundary";
        }
        /// Binds the object to its model and initializes its coordinate indices.
        ///
        /// @param[in] p_assembly Assembly that owns the model registries and coordinate layout.
        void initialize(Assembly &p_assembly) override;
        /// Computes the additive force and tangent terms for coordinate reduction.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @param[in] p_R0 Full residual before this reduction step, indexed by global coordinate
        ///     number.
        /// @param[in] p_K_indices Zero-based COO row and column indices [2, nnz] of the tangent.
        /// @param[in] p_K_values Tangent entries [nnz] in the order of the COO indices.
        /// @param[in] p_if_onlyforce Return only the force response when true; otherwise include the
        ///     tangent.
        /// @return Residual correction R; with the tangent, also K_indices [2, nnz] and K_values [nnz].
        virtual std::vector<torch::Tensor> modify_R_K(const std::vector<torch::Tensor> &p_RGC,
                                                      const torch::Tensor &p_R0,
                                                      const torch::Tensor &p_K_indices = {},
                                                      const torch::Tensor &p_K_values = {},
                                                      bool p_if_onlyforce = false) const;
        /// Updates the per-block masks for this object's coordinate requirements.
        ///
        /// @param[in,out] p_RGC_remain_index Per-block Boolean masks marking retained degrees of
        ///     freedom.
        /// @return The supplied masks, after applying this object's requirements.
        std::vector<torch::Tensor> &set_required_DoFs(
            std::vector<torch::Tensor> &p_RGC_remain_index) const override;
        /// Applies this object's kinematic prescription to the full coordinate blocks.
        ///
        /// @param[in,out] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @return The supplied full coordinate blocks with dependent coordinates rebuilt.
        std::vector<torch::Tensor> &modify_RGC(std::vector<torch::Tensor> &p_RGC) const override;
    };
} // namespace torchfea
