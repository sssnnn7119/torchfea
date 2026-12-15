#pragma once

#include "controller.h"

#include <filesystem>
#include <string>
#include <vector>

namespace example
{
    /// Writes the rotation increment gradient at the original part nodes.
    ///
    /// @param[in] p_path Sensitivity CSV file.
    /// @param[in] p_part Source part name.
    /// @param[in] p_nodes Reference positions before order elevation.
    /// @param[in] p_gradient Total derivatives of the rotation increment in node order.
    void write_sensitivity(const std::filesystem::path &p_path, const std::string &p_part, const torch::Tensor &p_nodes,
                           const torch::Tensor &p_gradient);

    /// Writes the rotation increment gradient for one Neo-Hookean material.
    ///
    /// @param[in] p_path Sensitivity CSV file.
    /// @param[in] p_part Source part name.
    /// @param[in] p_element Element block name.
    /// @param[in] p_material Material name in the block.
    /// @param[in] p_moduli CPU vector of the shear and bulk moduli.
    /// @param[in] p_gradient Total derivatives in the same order as the moduli.
    void write_material_sensitivity(const std::filesystem::path &p_path, const std::string &p_part,
                                    const std::string &p_element, const std::string &p_material,
                                    const torch::Tensor &p_moduli, const torch::Tensor &p_gradient);

    /// Writes each instance's full displacements beside its placed nodes.
    /// @param[in] p_path Displacement CSV file.
    /// @param[in] p_assembly Numbered CPU model.
    /// @param[in] p_rgc Full CPU displacement field.
    /// @param[in] p_instances Instances to export in CSV row order.
    void write_displacements(const std::filesystem::path &p_path, const torchfea::Assembly &p_assembly,
                             const torch::Tensor &p_rgc, const std::vector<std::string> &p_instances);

    /// Saves one static result and the full displacements of selected instances.
    ///
    /// @param[in] p_output Directory for the result and displacement CSV.
    /// @param[in] p_name Solved work condition and output file stem.
    /// @param[in] p_controller Controller retaining the solved assembly.
    /// @param[in] p_instances Instances to export in CSV row order.
    /// @param[in] p_point Optional reference point for reporting translations and rotations.
    /// @return Reference-point components on CPU, or an undefined tensor if omitted.
    torch::Tensor save_result(const std::filesystem::path &p_output, const std::string &p_name,
                              torchfea::FEAController &p_controller, const std::vector<std::string> &p_instances,
                              const std::string &p_point = {});
} // namespace example
