#pragma once
#include "model/boundarys/base.h"

namespace torchfea
{
    /// Fixes selected Cartesian components of a named node set.
    class BoundaryCondition final : public BaseBoundary
    {
      public:
        /// Adds the component mask to every node in the selected set.
        /// @param[in] p_boundary Nodal boundary definition.
        /// @param[in] p_instance Placed instance with named node sets.
        /// @param[in,out] p_fixed Accumulated nodal and reference-point masks.
        void apply(const BoundaryDefinition &p_boundary, const Instance &p_instance,
                   FixedComponents &p_fixed) const override;

      private:
        /// Checks that the node set exists on the named instance.
        /// @param[in] p_boundary Nodal boundary definition.
        /// @param[in] p_instance Placed instance with named node sets.
        /// @param[in] p_reference_count Number of registered reference points.
        void validate_target(const BoundaryDefinition &p_boundary, const Instance &p_instance,
                             size_t p_reference_count) const override;
        /// Returns the mask for the three Cartesian node components.
        int component_mask() const override;
    };

    /// Fixes selected translation or rotation components of a reference point.
    class BoundaryConditionRp final : public BaseBoundary
    {
      public:
        /// Adds the component mask to the selected reference point.
        /// @param[in] p_boundary Reference-point boundary definition.
        /// @param[in] p_instance Placed instance.
        /// @param[in,out] p_fixed Accumulated nodal and reference-point masks.
        void apply(const BoundaryDefinition &p_boundary, const Instance &p_instance,
                   FixedComponents &p_fixed) const override;

      private:
        /// Checks that the reference point is registered.
        /// @param[in] p_boundary Reference-point boundary definition.
        /// @param[in] p_instance Placed instance.
        /// @param[in] p_reference_count Number of registered reference points.
        void validate_target(const BoundaryDefinition &p_boundary, const Instance &p_instance,
                             size_t p_reference_count) const override;
        /// Returns the mask for the six reference-point components.
        int component_mask() const override;
    };
} // namespace torchfea
