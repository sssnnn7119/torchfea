#pragma once

#include "model/obj_base.h"

namespace torchfea
{
    /// Base for kinematic maps and their residual and tangent contributions.
    class BaseConstraint : public BaseObj
    {
      public:
        /// Reports the Python class name used for automatic registry keys.
        ///
        /// @return Original class name, with static storage duration.
        std::string_view class_name() const noexcept override
        {
            return "BaseConstraint";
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
        /// Lists global coordinates read during constraint reconstruction.
        ///
        /// @return Zero-based global input coordinate indices as a CPU int64 vector.
        virtual torch::Tensor get_input_dofs() const;
        /// Lists global coordinates written during constraint reconstruction.
        ///
        /// @return Zero-based global dependent coordinate indices as a CPU int64 vector.
        virtual torch::Tensor get_output_dofs() const;
    };
} // namespace torchfea
