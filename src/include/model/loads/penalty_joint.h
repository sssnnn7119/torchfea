#pragma once

#include "model/loads/base.h"

#include <tuple>

namespace torchfea
{
    /// Penalty joint geometry shared by both reference-point joint types.
    /// Corresponds to Python _PenaltyJoint, whose leading underscore and capital are reserved in C++.
    class PenaltyJoint : public BaseLoad
    {
    public:
        /// Constructs a joint between two reference points.
        ///
        /// @param[in] p_rp_name1 First reference point name.
        /// @param[in] p_rp_name2 Second reference point name.
        /// @param[in] p_connection_point Initial global anchor coordinates [3].
        /// @param[in] p_k Finite positive penalty stiffness.
        PenaltyJoint(std::string p_rp_name1, std::string p_rp_name2, const torch::Tensor &p_connection_point,
                     double p_k);

        /// Returns the Python class name for registration.
        ///
        /// @return Class name with static storage duration.
        std::string_view class_name() const noexcept override
        {
            return "_PenaltyJoint";
        }
        /// Reads penalty stiffness.
        ///
        /// @return View of the stored penalty stiffness.
        torch::Tensor k() const;
        /// Updates penalty stiffness.
        ///
        /// @param[in] p_value New penalty stiffness.
        void k(double p_value);
        /// Reads global anchor position.
        ///
        /// @return View of the stored global anchor position.
        torch::Tensor connection_point() const;
        /// Updates global anchor position.
        ///
        /// @param[in] p_value New global anchor position.
        void connection_point(const torch::Tensor &p_value);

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

        /// Name of the first reference point.
        std::string m_rp_name1;
        /// Name of the second reference point.
        std::string m_rp_name2;

    protected:
        /// Projects motion onto the penalized components.
        ///
        /// @param[in] p_motion Relative translation and rotation [6].
        /// @return Constrained relative motion.
        /// @throws std::logic_error When called on the joint base.
        virtual torch::Tensor _constrained_motion(const torch::Tensor &p_motion) const;
        /// Projects the relative motion and both coordinate derivatives.
        ///
        /// @param[in] p_motion Relative translation and rotation [6].
        /// @param[in] p_jacobian Derivative of relative motion [6, 12].
        /// @param[in] p_hessian Second derivative of relative motion [6, 12, 12].
        /// @return Constrained motion, Jacobian and Hessian.
        /// @throws std::logic_error When called on the joint base.
        virtual std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> _constrain_derivatives(
            const torch::Tensor &p_motion, const torch::Tensor &p_jacobian,
            const torch::Tensor &p_hessian) const;

    private:
        /// Coordinate block index of reference point 1.
        int64_t m_rp_index1 = -1;
        /// Coordinate block index of reference point 2.
        int64_t m_rp_index2 = -1;
        /// Initial position of reference point 1 [3].
        torch::Tensor m_node1;
        /// Initial position of reference point 2 [3].
        torch::Tensor m_node2;

        /// Evaluates relative motion in the frame of the first reference point.
        ///
        /// @param[in] p_q1 Translation and rotation at the first reference point [6].
        /// @param[in] p_q2 Translation and rotation at the second reference point [6].
        /// @return Relative anchor translation and principal rotation vector [6].
        torch::Tensor _relative_motion(const torch::Tensor &p_q1, const torch::Tensor &p_q2) const;
        /// Differentiates the joint kinematics in both reference point coordinates.
        ///
        /// @param[in] p_coordinates Concatenated coordinates of the two reference points [12].
        /// @return Motion [6], Jacobian [6, 12] and Hessian [6, 12, 12].
        std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> _motion_derivatives(
            const torch::Tensor &p_coordinates) const;
        /// Evaluates the quadratic joint penalty.
        ///
        /// @param[in] p_coordinates Concatenated coordinates of the two reference points [12].
        /// @return Scalar stored energy.
        torch::Tensor _energy(const torch::Tensor &p_coordinates) const;
        /// Gathers the two reference point coordinate blocks.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order.
        /// @return Combined translation and rotation coordinates [12].
        torch::Tensor _coordinates(const std::vector<torch::Tensor> &p_RGC) const;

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
