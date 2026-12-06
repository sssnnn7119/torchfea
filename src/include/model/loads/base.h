#pragma once
#include "model/energy_evaluation.h"
#include "model/loads/load.h"
#include "model/obj_base.h"
#include <memory>

namespace torchfea
{
    struct Part;

    /// Supplies the potential contribution and target rules of a load type.
    class BaseLoad : public BaseObject
    {
      public:
        /// Returns the number of load parameters in assembly order.
        virtual size_t parameter_count() const = 0;
        /// Validates the region or reference point of a registered load.
        /// @param[in] p_load The load's stored definition.
        /// @param[in] p_part Placed mesh with named node and cell tables.
        /// @param[in] p_reference_count Number of reference points.
        virtual void validate_target(const Load &p_load, const Part &p_part,
                                     size_t p_reference_count) const = 0;
        /// Marks the nodes to which this load contributes.
        /// @param[in] p_load The load's stored definition.
        /// @param[in] p_part Placed mesh with named tables.
        /// @param[in,out] p_active Markers in global node order.
        virtual void mark_nodes(const Load &p_load, const Part &p_part, std::vector<bool> &p_active) const;
        /// Returns the first affected reference-point component, if the load acts on one.
        virtual std::optional<int> reference_component() const;
        /// Initializes the integration data for a registered load.
        /// @param[in] p_load The load's stored definition.
        /// @param[in] p_part Placed mesh with named tables.
        /// @param[in] p_reference Undeformed Cartesian coordinates in mesh order.
        virtual void initialize(const Load &p_load, const Part &p_part, const Tensor &p_reference);
        /// Returns the nodal connectivity groups of this load.
        /// @return One connectivity tensor per integration group, empty for a reference-point load.
        const std::vector<Tensor> &nodal_cells() const { return m_nodal_cells; }
        /// Evaluates the load on a batch of cells or faces from one connectivity group.
        /// @param[in] p_positions Current coordinates in [cell, node, axis] order.
        /// @param[in] p_group Index of the connectivity group.
        /// @param[in] p_first_cell First row of the batch in the group.
        /// @param[in] p_parameters Current parameters of this load.
        /// @param[in] p_derivatives Requests the nodal residual.
        /// @param[in] p_tangent Requests the local tangent with the residual.
        /// @return Local energy and requested derivatives in node-major order.
        virtual EnergyEvaluation evaluate(const Tensor &p_positions, size_t p_group, int64_t p_first_cell,
                                          const Tensor &p_parameters, bool p_derivatives, bool p_tangent) const;
        /// Releases an owned load implementation.
        ~BaseLoad() override = default;

      protected:
        /// Stores initialized nodal connectivity in mesh order, grouped by integration rule.
        std::vector<Tensor> m_nodal_cells;
    };

    /// Constructs a concrete load for a persisted or ABI load kind.
    /// @param[in] p_kind Supported load kind.
    /// @return Owned load implementation.
    std::unique_ptr<BaseLoad> make_load(LoadKind p_kind);
} // namespace torchfea
