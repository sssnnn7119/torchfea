#pragma once

#include "controller.h"
#include "inp/records.h"

namespace torchfea::inp
{
    /// Converts the supported native model and static work conditions to an Abaqus job.
    ///
    /// @param[in] p_controller Native model and configured static solver to convert.
    /// @param[in] p_parts Registered source meshes, including unplaced parts.
    /// @param[in] p_nlgeom Enables finite-displacement kinematics in exported steps.
    /// @param[in] p_initial_increment Initial increment for exported static steps.
    /// @param[in] p_minimum_increment Minimum increment for exported static steps.
    /// @param[in] p_maximum_increment Maximum increment for exported static steps.
    /// @param[in] p_maximum_increments Accepted increment limit for exported static steps.
    /// @param[in] p_native_interactions Allows native interaction mappings when available.
    /// @return Owned part, material, assembly and step records.
    RecordList export_controller(const FEAController &p_controller,
                                 const std::map<std::string, std::shared_ptr<torchfea::Part>> &p_parts, bool p_nlgeom, double p_initial_increment,
                                 double p_minimum_increment, double p_maximum_increment,
                                 int64_t p_maximum_increments, bool p_native_interactions);
}  // namespace torchfea::inp
