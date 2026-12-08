#pragma once

#include "model/boundarys/base.h"

namespace torchfea
{
    /// Prescribes zero translation or rotation components on a reference point.
    class Boundary_Condition_RP : public BaseBoundary
    {
      public:
        /// Constructs the Boundary_Condition_RP from the supplied model data.
        ///
        /// @param[in] p_rp_name Name of the reference point in the assembly.
        /// @param[in] p_indexDoF Zero-based local component indices to prescribe.
        Boundary_Condition_RP(std::string p_rp_name, std::vector<int64_t> p_indexDoF = {0, 1, 2, 3, 4, 5});
        /// Reports the Python class name used for automatic registry keys.
        ///
        /// @return Original class name, with static storage duration.
        std::string_view class_name() const noexcept override
        {
            return "Boundary_Condition_RP";
        }
        /// Binds the object to its model and initializes its coordinate indices.
        ///
        /// @param[in] p_assembly Assembly that owns the model registries and coordinate layout.
        void initialize(Assembly &p_assembly) override;
        /// Applies this object's kinematic prescription to the full coordinate blocks.
        ///
        /// @param[in,out] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @return The supplied full coordinate blocks with dependent coordinates rebuilt.
        std::vector<torch::Tensor> &modify_RGC(std::vector<torch::Tensor> &p_RGC) const override;
        /// Updates the per-block masks for this object's coordinate requirements.
        ///
        /// @param[in,out] p_RGC_remain_index Per-block Boolean masks marking retained degrees of
        ///     freedom.
        /// @return The supplied masks, after applying this object's requirements.
        std::vector<torch::Tensor> &set_required_DoFs(
            std::vector<torch::Tensor> &p_RGC_remain_index) const override;
        /// Name of the reference point in the assembly.
        std::string m_rp_name;
        /// Zero-based local component indices to prescribe.
        std::vector<int64_t> m_indexDoF;

      private:
        /// Index of the constrained object's full coordinate block.
        int64_t m_constraint_index = -1;
    };
} // namespace torchfea
