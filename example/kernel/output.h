#pragma once

#include "controller.h"

#include <filesystem>
#include <string>
#include <vector>

namespace example
{
    /// Saves one static result and the full displacements of selected instances.
    ///
    /// @param[in] p_output Directory for the result and displacement CSV.
    /// @param[in] p_name Solved work condition and output file stem.
    /// @param[in] p_controller Controller retaining the solved runtime.
    /// @param[in] p_instances Instances to export in CSV row order.
    /// @param[in] p_point Optional reference point for reporting translations and rotations.
    /// @return Reference-point components on CPU, or an undefined tensor if omitted.
    torch::Tensor save_result(const std::filesystem::path &p_output, const std::string &p_name,
                              const torchfea::FEAController &p_controller,
                              const std::vector<std::string> &p_instances, const std::string &p_point = {});
}  // namespace example
