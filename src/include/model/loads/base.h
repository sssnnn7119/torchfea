#pragma once
#include "model/obj_base.h"
#include "utils/tensor.h"
#include <memory>
#include <span>
#include <utility>
#include <variant>

namespace torchfea
{
    class Assembly;
    struct PlacedMesh;

    /// Identifies the built-in load at the archive and C interfaces.
    enum class LoadKind
    {
        pressure, body_force, concentrated_force, moment, penalty_dof, spring_rp_rp, spring_rp_point,
        single_dof_joint, spherical_joint, contact, contact_self
    };

    /// Returns the number of prescribed scalar parameters for a built-in load.
    /// @param[in] p_kind Load type supplied by the caller or archive.
    /// @return Expected length of the parameter tensor.
    size_t load_parameter_count(LoadKind p_kind);

    /// Owns a prescribed load and its initialized integration data.
    class BaseLoad : public BaseObj
    {
      public:
        /// Returns the numerical load type used at the archive and C boundaries.
        /// @return Kind of this load.
        virtual LoadKind kind() const = 0;
        /// Copies the concrete load for an independent analysis or parameter update.
        /// @return Load object with the same prescribed data and integration state.
        virtual std::shared_ptr<BaseLoad> clone() const = 0;
        /// Returns the current parameters.
        /// @return Borrowed parameter tensor retaining design derivatives.
        const Tensor &parameters() const { return this->m_parameters; }
        /// Borrows the contiguous CPU parameters of a registered load.
        /// @return Prescribed values in load parameter order.
        std::span<const double> values() const;
        /// Replaces the working parameters while retaining their autograd history.
        /// @param[in] p_parameters Flat tensor on the execution device in this load's parameter order.
        void set_parameters(Tensor p_parameters);

        /// Collects the persistent object attributes and prescribed load parameters.
        /// @return Base load fields keyed by name.
        Fields _serialize() const override;

        /// Validates the selected mesh region or reference points.
        /// @param[in] p_part Placed mesh with named node and cell tables.
        /// @param[in] p_reference_count Number of reference points.
        virtual void validate_target(const PlacedMesh &p_part, size_t p_reference_count) const = 0;
        /// Marks the redundant DOFs needed by this load.
        /// @param[in] p_part Placed mesh with named tables.
        /// @param[in,out] p_active Markers in full RGC order.
        virtual void mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const = 0;
        /// Prepares the load's indices and integration data.
        /// @param[in] p_assembly Assembly supplying the placed mesh and reference coordinates.
        void initialize(const Assembly &p_assembly) override = 0;

        /// Returns the applied force and its derivative in the full RGC layout.
        /// @param[in] p_RGC Redundant coordinate fields in assembly order.
        /// @param[in] p_if_onlyforce Omits the tangent when true.
        /// @return Force indices and values, followed by COO tangent indices and values when requested.
        virtual std::vector<Tensor> get_stiffness(at::TensorList p_RGC, bool p_if_onlyforce = false) const;
        /// Returns the conservative work of the load on the supplied state.
        /// @param[in] p_RGC Redundant coordinate fields in assembly order.
        /// @return Scalar work, or an undefined tensor for a nonconservative load.
        virtual Tensor get_potential_energy(at::TensorList p_RGC) const;
        /// Reports that an undeformed force is specific to the load type.
        /// @throws std::logic_error Always, unless reimplemented by a concrete class.
        static Tensor get_F0();
        /// Releases the owned load data.
        ~BaseLoad() override = default;

      protected:
        Tensor m_indices_matrix; ///< COO tangent coordinates declared by the load.
        Tensor m_indices_force; ///< RGC indices of the load's applied force.
        Tensor m_index_matrix_coalesce; ///< Mapping from local tangent entries to sparse slots.
        Tensor m_parameters; ///< Prescribed parameters retained by the load.

        /// Stores the concrete load's prescribed parameters.
        /// @param[in] p_parameters Parameter tensor retained by the load.
        explicit BaseLoad(Tensor p_parameters);

        /// Computes the force and optional tangent of the concrete load.
        /// @param[in] p_RGC Redundant coordinate fields in assembly order.
        /// @param[in] p_if_onlyforce Omits the tangent when true.
        /// @return Force indices and values, followed by the optional sparse tangent.
        virtual std::vector<Tensor> _get_stiffness(at::TensorList p_RGC, bool p_if_onlyforce) const = 0;
        /// Computes the work of the concrete load.
        /// @param[in] p_RGC Redundant coordinate fields in assembly order.
        /// @return Scalar load work.
        virtual Tensor _get_potential_energy(at::TensorList p_RGC) const = 0;

    };

    /// Scales a prescribed load's contribution during continuation.
    class ContinuousLoad : public BaseLoad
    {
      public:
        /// Returns the current continuation factor.
        /// @return Scalar or scalar tensor weighting the applied load.
        const std::variant<double, Tensor> &continuation_factor() const { return this->m_continuation_factor; }
        /// Stores the factor used by the next continuation evaluation.
        /// @param[in] p_value Scalar or scalar tensor weighting the applied load.
        void continuation_factor(std::variant<double, Tensor> p_value);
        /// Returns the applied force and tangent scaled by the continuation factor.
        /// @param[in] p_RGC Redundant coordinate fields in assembly order.
        /// @param[in] p_if_onlyforce Omits the tangent when true.
        /// @return Scaled forces and optional sparse tangent in full RGC order.
        std::vector<Tensor> get_stiffness(at::TensorList p_RGC, bool p_if_onlyforce = false) const override;
        /// Returns the work scaled by the continuation factor.
        /// @param[in] p_RGC Redundant coordinate fields in assembly order.
        /// @return Scaled scalar work.
        Tensor get_potential_energy(at::TensorList p_RGC) const override;

      protected:
        using BaseLoad::BaseLoad;

      private:
        std::variant<double, Tensor> m_continuation_factor = 1.0; ///< Current fraction of the prescribed load.

        /// Converts the continuation factor to the device and precision of the response.
        /// @param[in] p_reference Force, tangent or energy tensor.
        /// @return Scalar factor on the reference device and dtype.
        Tensor _factor_like(const Tensor &p_reference) const;
    };

} // namespace torchfea
