#pragma once
#include "model/loads/base.h"

namespace torchfea
{
    /// Integrates a uniform scalar pressure over a named surface.
    class Pressure final : public ContinuousLoad
    {
      public:
        /// Returns the number of independent pressure parameters.
        size_t parameter_count() const override;
        /// Checks that the selected surface belongs to the placed mesh.
        /// @param[in] p_load The load's stored definition.
        /// @param[in] p_part Placed mesh with named surfaces.
        /// @param[in] p_reference_count Number of reference points.
        void validate_target(const Load &p_load, const Part &p_part, size_t p_reference_count) const override;
        /// Marks the nodes of all face types in the loaded surface.
        /// @param[in] p_load The load's stored definition.
        /// @param[in] p_part Placed mesh with named surfaces.
        /// @param[in,out] p_active Markers in global node order.
        void mark_nodes(const Load &p_load, const Part &p_part, std::vector<bool> &p_active) const override;

      private:
        /// Builds one pressure integration block per face width.
        /// @param[in] p_load The load's stored definition.
        /// @param[in] p_part Placed mesh with named surfaces.
        /// @param[in] p_reference Undeformed Cartesian coordinates in mesh order.
        /// @return Integration blocks in face-width order.
        std::vector<Component> integration_blocks(const Load &p_load, const Part &p_part,
                                                  const Tensor &p_reference) const override;
    };
} // namespace torchfea
