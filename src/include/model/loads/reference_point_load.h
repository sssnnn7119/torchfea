#pragma once
#include "model/loads/base.h"

namespace torchfea
{
    /// Applies a three-component load to a reference point's translation or rotation.
    class ReferencePointLoad : public ContinuousLoad
    {
      public:
        /// Returns the number of applied Cartesian components.
        size_t parameter_count() const override;
        /// Checks that the referenced point has been registered.
        /// @param[in] p_load The load's stored definition.
        /// @param[in] p_part Placed mesh.
        /// @param[in] p_reference_count Number of reference points.
        void validate_target(const Load &p_load, const Part &p_part, size_t p_reference_count) const override;
        /// Returns the offset of the three affected reference-point components.
        std::optional<int> reference_component() const override;

      protected:
        /// Selects the first of the three affected components.
        /// @param[in] p_component Reference-point translation or rotation offset.
        explicit ReferencePointLoad(int p_component);

      private:
        int m_component;
    };

    /// Applies a force to the translational coordinates of a reference point.
    class ConcentrateForce final : public ReferencePointLoad
    {
      public:
        /// Selects the reference-point translation components.
        ConcentrateForce();
    };

    /// Applies a moment to the rotational coordinates of a reference point.
    class Moment final : public ReferencePointLoad
    {
      public:
        /// Selects the reference-point rotation components.
        Moment();
    };
} // namespace torchfea
