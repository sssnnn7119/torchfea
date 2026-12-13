#pragma once

#include "inp/records.h"
#include "part/elements/materials/base.h"

namespace torchfea::inp
{
    /// Reads the constant material law of one solid section.
    /// @param[in] p_material Material record referenced by the section.
    /// @return Material definition in native parameter order.
    std::shared_ptr<const MaterialDefinition> import_material(const Material &p_material);

    /// Collects working inputs for grouping elements with identical material constants.
    /// @param[in] p_material Working constitutive model.
    /// @return Native law name and scalar fields in parameter order, with interleaved Ogden terms.
    std::pair<std::string, std::vector<torch::Tensor>> material_fields(const MaterialsBase &p_material);

    /// Converts one unique set of constants to an Abaqus material.
    /// @param[in] p_name Generated material identifier.
    /// @param[in] p_type Native law returned by material_fields.
    /// @param[in] p_values Finite scalar values for one element.
    /// @return Material with an elastic or hyperelastic record.
    std::unique_ptr<Material> export_material(const std::string &p_name, const std::string &p_type,
                                             const std::vector<double> &p_values);
}  // namespace torchfea::inp
