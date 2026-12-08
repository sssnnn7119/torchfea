#pragma once

#include "model/loads/base.h"
#include <variant>

namespace torchfea
{
    /// Scales load force, tangent and energy by the current continuation factor.
    class ContinuousLoad : public BaseLoad
    {
      public:
        /// Reports the Python class name used for automatic registry keys.
        ///
        /// @return Original class name, with static storage duration.
        std::string_view class_name() const noexcept override
        {
            return "ContinuousLoad";
        }
        /// Accesses the scalar multiplier for this load.
        ///
        /// @return Scalar multiplier applied to the current load response.
        const std::variant<double, torch::Tensor> &continuation_factor() const;
        /// Accesses the scalar multiplier for this load.
        ///
        /// @param[in] p_value Scalar multiplier applied to the current load response.
        void continuation_factor(std::variant<double, torch::Tensor> p_value);
        /// Evaluates the external force and its tangent in global coordinates.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @param[in] p_if_onlyforce Return only the force response when true; otherwise include the
        ///     tangent.
        /// @return Force indices and force values, followed by COO stiffness indices and values when
        ///     requested.
        std::vector<torch::Tensor> get_stiffness(const std::vector<torch::Tensor> &p_RGC,
                                                 bool p_if_onlyforce = false) const override;
        /// Evaluates the external potential used by the static assembly.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @return Scalar external potential.
        torch::Tensor get_potential_energy(const std::vector<torch::Tensor> &p_RGC) const override;
        /// Detaches this object's tensor attributes for the solver cleanup traversal.
        ///
        /// @param[in,out] p_graph Traversal retaining object identities and shared storage.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

      private:
        /// Scalar multiplier applied to the current load response.
        std::variant<double, torch::Tensor> m_continuation_factor = 1.;
        /// Creates the continuation factor with the reference tensor's dtype and device.
        ///
        /// @param[in] p_reference Tensor supplying the destination dtype and device.
        /// @return Scalar factor on the reference device, preserving differentiation of a tensor factor.
        torch::Tensor _factor_like(const torch::Tensor &p_reference) const;
    };
    /// Python compatibility name for the continuation-scaled load base.
    using ContinuationLoad = ContinuousLoad;
} // namespace torchfea
