#pragma once

#include "inp/records.h"

#include <cstdint>

namespace torchfea
{
    class FEAController;
}

namespace torchfea::inp
{
    /// Creates an editable Abaqus static job from the undeformed assembly.
    ///
    /// @param[in] p_controller Native model to convert.
    /// @param[in] p_nlgeom Enable geometric nonlinearity in the Abaqus step.
    /// @param[in] p_initial_increment Initial load increment.
    /// @param[in] p_minimum_increment Smallest permitted load increment.
    /// @param[in] p_maximum_increment Largest permitted load increment.
    /// @param[in] p_maximum_increments Maximum increments in the static step.
    /// @param[in] p_native_interactions Allow ideal connector representations for penalty joints.
    /// @return Top-level records of the Abaqus job.
    RecordList export_controller(const FEAController &p_controller, bool p_nlgeom, double p_initial_increment,
                                 double p_minimum_increment, double p_maximum_increment,
                                 int64_t p_maximum_increments, bool p_native_interactions);
} // namespace torchfea::inp
