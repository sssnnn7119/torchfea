#pragma once
#include <nlohmann/json_fwd.hpp>
#include <map>
#include <vector>
#include <string>
#include <string_view>

namespace torchfea
{
    /// Groups ordered keyword indices into the part, material, assembly and step views.
    /// @param[in] p_records JSON array of record type, keyword and inline-set presence.
    /// @return JSON groups with indices into the caller's record sequence.
    std::string inp_views(std::string_view p_records);

    /// Resolves numeric and nested sets once for all consumers of a part.
    /// @param[in] p_blocks Set name, members and generate flag for each definition.
    /// @return Original positive labels keyed by set name.
    std::map<std::string,std::vector<int>> inp_mesh_sets(const nlohmann::json &p_blocks);
    /// Resolves named or generated Abaqus sets into sorted, unique labels.
    /// @param[in] p_request JSON array containing the name, set definitions and numeric-only flag.
    /// @return JSON array of original Abaqus labels.
    std::string inp_set_labels(std::string_view p_request);

    /// Composes the INP translation and rotation about a line into a placement matrix.
    /// @param[in] p_translation Optional three translation components.
    /// @param[in] p_rotation Optional axis endpoints and angle in degrees (seven values).
    /// @param[out] p_matrix Row-major 4x4 homogeneous transformation.
    void inp_placement(const double *p_translation, const double *p_rotation, double *p_matrix);
} // namespace torchfea
