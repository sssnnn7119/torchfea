#pragma once
#include "model/loads/load.h"
#include "model/obj_base.h"
#include "types/equilibrium.h"
#include <span>
#include <utility>

namespace torchfea
{
    class AssemblyAnalysis;
    struct Part;

    /// Owns a prescribed load and its initialized integration data.
    class BaseLoad : public BaseObject
    {
      public:
        /// Returns the numerical load type used at the archive and C boundaries.
        /// @return Kind of this load.
        LoadKind kind() const { return m_kind; }
        /// Returns the current parameters.
        /// @return Borrowed parameter tensor retaining design derivatives.
        const Tensor &parameters() const { return m_parameters; }
        /// Borrows the contiguous CPU parameters of a registered load.
        /// @return Prescribed values in load parameter order.
        std::span<const double> values() const;
        /// Records the type, target and parameters for export.
        /// @return Load definition suitable for the archive or C interface.
        Load definition() const;
        /// Replaces the working parameters while retaining their autograd history.
        /// @param[in] p_parameters Flat tensor on the execution device in this load's parameter order.
        void set_parameters(Tensor p_parameters);
        /// Validates the selected mesh region or reference points.
        /// @param[in] p_part Placed mesh with named node and cell tables.
        /// @param[in] p_reference_count Number of reference points.
        virtual void validate_target(const Part &p_part, size_t p_reference_count) const = 0;
        /// Marks the redundant DOFs needed by this load.
        /// @param[in] p_part Placed mesh with named tables.
        /// @param[in,out] p_active Markers in full RGC order.
        virtual void mark_dofs(const Part &p_part, std::vector<bool> &p_active) const = 0;
        /// Prepares the load's indices and integration data.
        /// @param[in] p_assembly Assembly supplying the placed mesh and reference coordinates.
        virtual void initialize(const AssemblyAnalysis &p_assembly) = 0;
        /// Returns a load's indexed equilibrium contribution in full RGC order.
        /// @param[in] p_rgc Flat redundant displacements and rotations on the execution device.
        /// @param[in] p_tangent Requests the tangent. Pass false for residual only.
        /// @return Indexed residual and optional COO tangent.
        virtual EquilibriumContribution assemble_rgc(const Tensor &p_rgc, bool p_tangent = true) const = 0;
        /// Returns a load's conservative potential in full RGC coordinates.
        /// @param[in] p_rgc Current redundant displacements and rotations.
        /// @return Scalar potential or an undefined tensor for a nonconservative load.
        virtual Tensor potential_energy(const Tensor &p_rgc) const = 0;
        /// Selects the contribution weight during continuation.
        /// @param[in] p_factor Current continuation factor.
        /// @return Weight applied to the residual, tangent and potential.
        virtual double response_weight(double p_factor) const;
        /// Releases the owned load data.
        ~BaseLoad() override = default;

      protected:
        /// Stores the concrete load's prescribed parameters.
        /// @param[in] p_kind Kind of the concrete load.
        /// @param[in] p_parameters Parameter tensor retained by the load.
        BaseLoad(LoadKind p_kind, Tensor p_parameters) : m_kind(p_kind), m_parameters(std::move(p_parameters)) {}

      private:
        /// Records this load's target data for export.
        /// @param[in,out] p_definition Record receiving the selected target.
        virtual void describe_target(Load &p_definition) const = 0;

        LoadKind m_kind; ///< Concrete load kind for serialization and inspection.
        Tensor m_parameters; ///< Working parameter values retained by this load.
    };

    /// Scales a prescribed load's contribution during continuation.
    class ContinuousLoad : public BaseLoad
    {
      public:
        /// Returns the current continuation factor.
        /// @param[in] p_factor Current continuation factor.
        /// @return Weight of the load response.
        double response_weight(double p_factor) const override { return p_factor; }

      protected:
        using BaseLoad::BaseLoad;
    };

} // namespace torchfea
