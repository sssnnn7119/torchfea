#pragma once

#include "model/obj_base.h"

namespace torchfea
{
    /// Base for external forces, load tangents and their potential energy.
    class BaseLoad : public BaseObj
    {
      public:
        /// Initializes empty global load entries and a float64 parameter vector.
        BaseLoad();

        /// Reports the Python class name used for automatic registry keys.
        ///
        /// @return Original class name, with static storage duration.
        std::string_view class_name() const noexcept override
        {
            return "BaseLoad";
        }
        /// Binds the object to its model and initializes its coordinate indices.
        ///
        /// @param[in] p_assembly Assembly that owns the model registries and coordinate layout.
        void initialize(Assembly &p_assembly) override;
        /// Evaluates the external force and its tangent in global coordinates.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @param[in] p_if_onlyforce Return only the force response when true; otherwise include the
        ///     tangent.
        /// @return Force indices and force values, followed by COO stiffness indices and values when
        ///     requested.
        virtual std::vector<torch::Tensor> get_stiffness(const std::vector<torch::Tensor> &p_RGC,
                                                         bool p_if_onlyforce = false) const;
        /// Evaluates the external potential used by the static assembly.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @return Scalar external potential.
        virtual torch::Tensor get_potential_energy(const std::vector<torch::Tensor> &p_RGC) const;
        /// Reports that the base load has no reference force implementation.
        ///
        /// @throws std::logic_error On every call, matching the Python base method.
        [[noreturn]] static void get_F0();

        /// Detaches this object's tensor attributes for the solver cleanup traversal.
        ///
        /// @param[in,out] p_graph Traversal retaining object identities and shared storage.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

        /// Load parameter tensor used by work conditions and load differentiation.
        torch::Tensor m_parameters;

      protected:
        /// Zero-based COO global stiffness indices [2, nnz].
        torch::Tensor m_indices_matrix;
        /// Zero-based global indices of the force entries.
        torch::Tensor m_indices_force;
        /// Mapping from uncoalesced stiffness entries to their coalesced positions.
        torch::Tensor m_index_matrix_coalesce;
        /// Evaluates this load's unscaled force and tangent in global coordinates.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @param[in] p_if_onlyforce Return only the force response when true; otherwise include the
        ///     tangent.
        /// @return Force indices and force values, followed by COO stiffness indices and values when
        ///     requested.
        virtual std::vector<torch::Tensor> _get_stiffness(const std::vector<torch::Tensor> &p_RGC,
                                                          bool p_if_onlyforce = false) const;
        /// Evaluates the unscaled external potential of this load.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @return Scalar external potential.
        virtual torch::Tensor _get_potential_energy(const std::vector<torch::Tensor> &p_RGC) const;
    };
} // namespace torchfea
