#pragma once
#include "model/assembly/energy_term.h"
#include "model/loads/load.h"
#include "model/obj_base.h"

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
        /// Adds the nodal potential terms for the load.
        /// @param[in] p_load The load's stored definition.
        /// @param[in] p_part Placed mesh with named tables.
        /// @param[in] p_reference Undeformed Cartesian coordinates in mesh order.
        /// @param[in] p_parameter_offset First parameter of this load in the assembly.
        /// @param[in,out] p_terms Accumulated nodal potential terms in assembly order.
        virtual void append_energy_terms(const Load &p_load, const Part &p_part, const Tensor &p_reference,
                                         int64_t p_parameter_offset,
                                         std::vector<EnergyTerm> &p_terms) const = 0;
        /// Releases an owned load implementation.
        ~BaseLoad() override = default;
    };

    /// Associates each integration block with a parameter scaled by load continuation.
    class ContinuousLoad : public BaseLoad
    {
      public:
        /// Adds parameter-scaled nodal potential terms.
        /// @param[in] p_load The load's stored definition.
        /// @param[in] p_part Placed mesh with named tables.
        /// @param[in] p_reference Undeformed Cartesian coordinates in mesh order.
        /// @param[in] p_parameter_offset First parameter of this load in the assembly.
        /// @param[in,out] p_terms Accumulated nodal potential terms in assembly order.
        void append_energy_terms(const Load &p_load, const Part &p_part, const Tensor &p_reference,
                                 int64_t p_parameter_offset, std::vector<EnergyTerm> &p_terms) const final;

      protected:
        struct Component
        {
            std::unique_ptr<EnergyBlock> m_block;
            int m_parameter;
        };
        /// Creates the nodal blocks and parameter indices owned by this load type.
        /// @param[in] p_load The load's stored definition.
        /// @param[in] p_part Placed mesh with named tables.
        /// @param[in] p_reference Undeformed Cartesian coordinates in mesh order.
        /// @return Integration blocks in assembly order.
        virtual std::vector<Component> integration_blocks(const Load &p_load, const Part &p_part,
                                                          const Tensor &p_reference) const;
    };

    /// Returns the load implementation for a persisted or ABI load kind.
    /// @param[in] p_kind Supported load kind.
    /// @return Program-lifetime load implementation.
    const BaseLoad &load_model(LoadKind p_kind);
} // namespace torchfea
