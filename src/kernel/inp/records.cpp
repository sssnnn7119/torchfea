#include "inp/records.h"

#include "inp/text.h"
#include "utils/rotation.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <numbers>
#include <set>
#include <stdexcept>

namespace torchfea::inp
{
    namespace
    {
        /// Formats a floating-point field with the original locale-independent precision.
        ///
        /// @param[in] p_value Numeric field value.
        /// @return Decimal text suitable for an Abaqus data field.
        std::string number(const double p_value)
        {
            char buffer[64];
            const auto result =
                std::to_chars(buffer, buffer + sizeof(buffer), p_value, std::chars_format::general, 16);
            return std::string(buffer, result.ptr);
        }

        /// Formats a numeric row using comma-separated Abaqus fields.
        ///
        /// @param[in] p_values Read-only row of floating-point values.
        /// @return Joined numeric data line without a line terminator.
        std::string _numeric(const std::span<const double> p_values)
        {
            std::vector<std::string> entries;
            for (const auto value : p_values)
            {
                entries.push_back(number(value));
            }
            return text::join(entries, ", ");
        }
    }  // namespace

    void InpRecord::bind_source(const std::string &p_header, const std::vector<std::string> &p_data)
    {
        this->m_source_header = p_header;
        this->m_source_data = p_data;
        this->m_original_render = this->_render();
    }

    std::string InpRecord::to_text() const
    {
        const auto rendered = this->_render();
        if (!this->m_source_header.empty() && rendered == this->m_original_render)
        {
            return this->m_source_header + text::join(this->m_source_data, "");
        }
        std::string comments;
        for (const auto &line : this->m_source_data)
        {
            if (text::trim(line).starts_with("**"))
            {
                comments += line;
            }
        }
        return rendered + comments;
    }

    std::string InpRecord::_render() const
    {
        const std::string newline = this->m_source_header.find("\r\n") != std::string::npos ? "\r\n" : "\n";
        auto header_text = this->m_source_header;
        std::erase(header_text, '\n');
        std::erase(header_text, '\r');
        header_text = text::trim(header_text);
        const auto fields =
            header_text.empty() ? std::vector<std::string>{} : text::_fields(header_text.substr(1));
        std::vector<std::string> extra;
        const auto known = this->get_known_parameters();
        for (size_t i = 1; i < fields.size(); ++i)
        {
            const auto &token = fields[i];
            const auto key = text::lower(text::trim(token.substr(0, token.find('='))));
            if (std::find(known.begin(), known.end(), key) == known.end())
            {
                extra.push_back(token);
            }
        }
        std::vector<std::string> parameters;
        for (const auto &[name, value] : this->get_header_values())
        {
            if (!value)
            {
                parameters.push_back(name);
            }
            else
            {
                const auto quoted = value->find(',') != std::string::npos ? "\"" + *value + "\"" : *value;
                parameters.push_back(name + "=" + quoted);
            }
        }
        std::string header = "*" + std::string(this->get_keyword());
        for (const auto &token : parameters)
        {
            header += ", " + token;
        }
        for (const auto &token : extra)
        {
            header += ", " + token;
        }
        header += newline;
        for (const auto &line : this->get_data_lines())
        {
            header += line + newline;
        }
        return header;
    }

    std::string RecordList::to_text() const
    {
        std::string result;
        for (const auto &record : this->m_records)
        {
            if (!record)
            {
                throw std::invalid_argument("Expected an INP record.");
            }
            result += record->to_text();
        }
        return result;
    }

    std::string RawRecord::to_text() const
    {
        return this->m_text;
    }

    std::vector<std::pair<std::string, std::optional<std::string>>> Nodes::get_header_values() const
    {
        std::vector<std::pair<std::string, std::optional<std::string>>> result;
        if (this->m_node_set)
        {
            result.emplace_back("nset", this->m_node_set);
        }
        return result;
    }

    std::vector<std::string> Nodes::get_data_lines() const
    {
        const auto labels = this->m_labels.to(torch::kCPU, torch::kLong).contiguous();
        const auto coordinates = this->m_coordinates.to(torch::kCPU, torch::kDouble).contiguous();
        const auto rows = coordinates.accessor<double, 2>();
        const auto ids = labels.accessor<int64_t, 1>();
        std::vector<std::string> result;
        for (int64_t i = 0; i < std::min(labels.numel(), coordinates.size(0)); ++i)
        {
            result.push_back(std::to_string(ids[i]) + ", " +
                             _numeric({rows[i].data(), static_cast<size_t>(coordinates.size(1))}));
        }
        return result;
    }

    std::vector<std::pair<std::string, std::optional<std::string>>> Elements::get_header_values() const
    {
        std::vector<std::pair<std::string, std::optional<std::string>>> result;
        result.emplace_back("type", this->m_element_type);
        if (this->m_element_set)
        {
            result.emplace_back("elset", this->m_element_set);
        }
        return result;
    }

    std::vector<std::string> Elements::get_data_lines() const
    {
        const auto labels = this->m_labels.to(torch::kCPU, torch::kLong);
        const auto connectivity = this->m_connectivity.to(torch::kCPU, torch::kLong);
        const auto ids = labels.accessor<int64_t, 1>();
        const auto nodes = connectivity.accessor<int64_t, 2>();
        std::vector<std::string> result;
        for (int64_t i = 0; i < std::min(labels.numel(), connectivity.size(0)); ++i)
        {
            std::vector<std::string> entries{std::to_string(ids[i])};
            for (int64_t j = 0; j < connectivity.size(1); ++j)
            {
                const auto node = std::to_string(nodes[i][j]);
                entries.push_back(this->m_node_instance ? *this->m_node_instance + "." + node : node);
            }
            for (size_t start = 0; start < entries.size(); start += 16)
            {
                const auto end = std::min(start + 16, entries.size());
                result.push_back(text::join({entries.begin() + start, entries.begin() + end}, ", ") +
                                 (end < entries.size() ? "," : ""));
            }
        }
        return result;
    }

    std::vector<std::pair<std::string, std::optional<std::string>>> LabelSet::get_header_values() const
    {
        std::vector<std::pair<std::string, std::optional<std::string>>> result{
            {text::lower(std::string(this->get_keyword())), this->m_name}};
        if (this->m_generate)
        {
            result.emplace_back("generate", std::nullopt);
        }
        if (this->m_instance)
        {
            result.emplace_back("instance", this->m_instance);
        }
        return result;
    }

    std::vector<std::string> LabelSet::get_data_lines() const
    {
        const size_t size = this->m_generate ? 3 : 16;
        std::vector<std::string> result;
        for (size_t i = 0; i < this->m_members.size(); i += size)
        {
            result.push_back(
                text::join({this->m_members.begin() + i,
                            this->m_members.begin() + std::min(i + size, this->m_members.size())},
                           ", "));
        }
        return result;
    }

    torch::Tensor LabelSet::get_numeric_labels() const
    {
        std::set<int64_t> result;
        if (this->m_generate)
        {
            for (size_t i = 0; i < this->m_members.size(); i += 3)
            {
                const auto start = text::integer(this->m_members.at(i));
                const auto end = text::integer(this->m_members.at(i + 1));
                const auto step = text::integer(this->m_members.at(i + 2));
                if (step == 0)
                {
                    throw std::invalid_argument("Zero set generation stride.");
                }
                // np.arange(start, end + 1, step) uses an exclusive upper bound.
                for (auto n = start; step > 0 ? n <= end : (n > end && n - 1 > end);)
                {
                    result.insert(n);
                    if ((step > 0 && n > std::numeric_limits<int64_t>::max() - step) ||
                        (step < 0 && n < std::numeric_limits<int64_t>::min() - step))
                    {
                        break;
                    }
                    n += step;
                }
            }
        }
        else
        {
            for (const auto &member : this->m_members)
            {
                result.insert(text::integer(member));
            }
        }
        return torch::tensor(std::vector<int64_t>(result.begin(), result.end()), torch::kLong);
    }

    std::vector<std::pair<std::string, std::optional<std::string>>> Surface::get_header_values() const
    {
        std::vector<std::pair<std::string, std::optional<std::string>>> result;
        result.emplace_back("type", this->m_surface_type);
        result.emplace_back("name", this->m_name);
        return result;
    }

    std::vector<std::string> Surface::get_data_lines() const
    {
        std::vector<std::string> result;
        for (const auto &entry : this->m_entries)
        {
            result.push_back(entry.m_target + (entry.m_face.empty() ? "" : ", " + entry.m_face) +
                             (entry.m_weight ? ", " + number(*entry.m_weight) : ""));
        }
        return result;
    }

    std::vector<std::pair<std::string, std::optional<std::string>>> SolidSection::get_header_values() const
    {
        std::vector<std::pair<std::string, std::optional<std::string>>> result;
        result.emplace_back("elset", this->m_element_set);
        result.emplace_back("material", this->m_material);
        return result;
    }

    std::vector<std::string> SolidSection::get_data_lines() const
    {
        return {this->m_thickness ? number(*this->m_thickness) : ","};
    }

    std::vector<std::pair<std::string, std::optional<std::string>>> NamedRecord::get_header_values() const
    {
        std::vector<std::pair<std::string, std::optional<std::string>>> result;
        result.emplace_back("name", this->m_name);
        return result;
    }

    NamedBlock::NamedBlock(std::string p_name, const std::string_view p_end_name)
        : NamedRecord(std::move(p_name))
    {
        if (!p_end_name.empty())
        {
            const std::string word = "End " + std::string(p_end_name);
            this->m_end = std::make_unique<RawRecord>(text::upper(word), "*" + word + "\n");
        }
    }

    std::string NamedBlock::to_text() const
    {
        auto result = this->InpRecord::to_text();
        result += this->m_content.to_text();
        if (this->m_end)
        {
            result += this->m_end->to_text();
        }
        return result;
    }

    std::vector<std::pair<std::string, std::optional<std::string>>> Step::get_header_values() const
    {
        return {{"name", this->m_name},
                {"nlgeom", this->m_nlgeom ? "YES" : "NO"},
                {"inc", std::to_string(this->m_maximum_increments)}};
    }

    std::vector<std::string> Elastic::get_data_lines() const
    {
        return {_numeric(std::array{this->m_young_modulus, this->m_poisson_ratio})};
    }

    std::vector<std::pair<std::string, std::optional<std::string>>> Hyperelastic::get_header_values() const
    {
        std::vector<std::pair<std::string, std::optional<std::string>>> result{
            {text::lower(this->m_model), std::nullopt}};
        const auto model = text::upper(this->m_model);
        if (model == "USER")
        {
            result.emplace_back("type", "COMPRESSIBLE");
            result.emplace_back("properties", std::to_string(this->m_constants.size()));
        }
        if (model == "OGDEN" || model == "POLYNOMIAL" || model == "REDUCED POLYNOMIAL")
        {
            result.emplace_back("n", std::to_string(this->m_order));
        }
        return result;
    }

    std::vector<std::string> Hyperelastic::get_data_lines() const
    {
        std::vector<std::string> result;
        for (size_t i = 0; i < this->m_constants.size(); i += 8)
        {
            result.push_back(_numeric(
                std::span(this->m_constants).subspan(i, std::min<size_t>(8, this->m_constants.size() - i))));
        }
        return result;
    }

    std::vector<std::string> Density::get_data_lines() const
    {
        return {number(this->m_value)};
    }

    std::vector<std::pair<std::string, std::optional<std::string>>> Instance::get_header_values() const
    {
        std::vector<std::pair<std::string, std::optional<std::string>>> result;
        result.emplace_back("name", this->m_name);
        result.emplace_back("part", this->m_part_name);
        return result;
    }

    std::vector<std::string> Instance::get_data_lines() const
    {
        std::vector<std::string> rows;
        if (this->m_translation || this->m_rotation)
        {
            rows.push_back(_numeric(this->m_translation.value_or(std::array<double, 3>{})));
        }
        if (this->m_rotation)
        {
            rows.push_back(_numeric(*this->m_rotation));
        }
        return rows;
    }

    torch::Tensor Instance::get_transform_matrix() const
    {
        auto transform = torch::eye(4, torch::kDouble);
        if (this->m_translation)
        {
            transform.narrow(0, 0, 3).select(1, 3).copy_(
                torch::tensor(at::ArrayRef<double>(*this->m_translation), torch::kDouble));
        }
        if (this->m_rotation)
        {
            const auto values = torch::tensor(at::ArrayRef<double>(*this->m_rotation), torch::kDouble);
            const auto origin = values.narrow(0, 0, 3);
            const auto axis = values.narrow(0, 3, 3) - origin;
            const auto matrix =
                Rotation::from_rotvec(axis / axis.norm() * (values[6] * (std::numbers::pi / 180.)))
                    .as_matrix()
                    .cpu();
            transform.narrow(0, 0, 3).narrow(1, 0, 3).copy_(matrix);
            auto translation = transform.narrow(0, 0, 3).select(1, 3);
            translation.copy_(matrix.matmul(translation) + origin - matrix.matmul(origin));
        }
        return transform;
    }

    std::vector<std::string> Static::get_data_lines() const
    {
        std::vector<double> values{this->m_initial_increment, this->m_time_period};
        if (this->m_minimum_increment)
        {
            values.push_back(*this->m_minimum_increment);
        }
        if (this->m_maximum_increment)
        {
            values.push_back(*this->m_maximum_increment);
        }
        return {_numeric(values)};
    }

    std::vector<std::string> Boundary::get_data_lines() const
    {
        std::vector<std::string> result;
        for (const auto &v : this->m_values)
        {
            result.push_back(v.m_target + ", " + std::to_string(v.m_first_dof) + ", " +
                             std::to_string(v.m_last_dof) + ", " + number(v.m_value));
        }
        return result;
    }

    std::vector<std::string> ConcentratedLoad::get_data_lines() const
    {
        std::vector<std::string> result;
        for (const auto &v : this->m_values)
        {
            result.push_back(v.m_target + ", " + std::to_string(v.m_dof) + ", " + number(v.m_magnitude));
        }
        return result;
    }

    std::vector<std::string> DistributedLoad::get_data_lines() const
    {
        std::vector<std::string> result;
        for (const auto &v : this->m_values)
        {
            result.push_back(v.m_target + ", " + v.m_load_type + ", " + number(v.m_magnitude));
        }
        return result;
    }

    std::vector<std::pair<std::string, std::optional<std::string>>> Coupling::get_header_values() const
    {
        std::vector<std::pair<std::string, std::optional<std::string>>> result;
        result.emplace_back("constraint name", this->m_name);
        result.emplace_back("ref node", this->m_reference_node);
        result.emplace_back("surface", this->m_surface);
        return result;
    }

    std::vector<std::string> Kinematic::get_data_lines() const
    {
        return {std::to_string(this->m_first_dof) + ", " + std::to_string(this->m_last_dof)};
    }

    std::vector<std::pair<std::string, std::optional<std::string>>> Spring::get_header_values() const
    {
        std::vector<std::pair<std::string, std::optional<std::string>>> result;
        result.emplace_back("elset", this->m_element_set);
        return result;
    }

    std::vector<std::string> Spring::get_data_lines() const
    {
        std::string dofs = this->m_first_dof ? std::to_string(*this->m_first_dof) : "";
        if (this->m_second_dof)
        {
            dofs += ", " + std::to_string(*this->m_second_dof);
        }
        return {dofs, number(this->m_stiffness)};
    }

    std::vector<std::pair<std::string, std::optional<std::string>>>
    ConnectorSection::get_header_values() const
    {
        std::vector<std::pair<std::string, std::optional<std::string>>> result;
        result.emplace_back("elset", this->m_element_set);
        return result;
    }

    std::vector<std::string> ConnectorSection::get_data_lines() const
    {
        std::vector<std::string> result{this->m_connection_type};
        if (this->m_first_orientation)
        {
            result.push_back(*this->m_first_orientation + ", " +
                             ((!this->m_second_orientation || this->m_second_orientation->empty())
                                  ? *this->m_first_orientation
                                  : *this->m_second_orientation));
        }
        return result;
    }

    std::vector<std::pair<std::string, std::optional<std::string>>> Orientation::get_header_values() const
    {
        std::vector<std::pair<std::string, std::optional<std::string>>> result;
        result.emplace_back("name", this->m_name);
        result.emplace_back("system", "RECTANGULAR");
        return result;
    }

    std::vector<std::string> Orientation::get_data_lines() const
    {
        std::vector<double> values(this->m_first_axis.begin(), this->m_first_axis.end());
        values.insert(values.end(), this->m_second_axis.begin(), this->m_second_axis.end());
        return {_numeric(values),
                std::to_string(this->m_rotation_axis) + ", " + number(this->m_additional_angle)};
    }

    std::vector<std::string> MultiPointConstraint::get_data_lines() const
    {
        std::vector<std::string> result;
        for (const auto &value : this->m_values)
        {
            result.push_back(value.m_constraint_type +
                             (value.m_nodes.empty() ? "" : ", " + text::join(value.m_nodes, ", ")));
        }
        return result;
    }

    std::vector<std::pair<std::string, std::optional<std::string>>> Output::get_header_values() const
    {
        std::vector<std::pair<std::string, std::optional<std::string>>> result{
            {text::lower(this->m_output_type), std::nullopt}};
        if (this->m_frequency)
        {
            result.emplace_back("frequency", std::to_string(*this->m_frequency));
        }
        return result;
    }

    std::vector<std::pair<std::string, std::optional<std::string>>> NodeOutput::get_header_values() const
    {
        std::vector<std::pair<std::string, std::optional<std::string>>> result;
        if (this->m_node_set)
        {
            result.emplace_back("nset", this->m_node_set);
        }
        return result;
    }

    std::vector<std::string> NodeOutput::get_data_lines() const
    {
        return {text::join(this->m_variables, ", ")};
    }

    std::vector<std::pair<std::string, std::optional<std::string>>> ElementOutput::get_header_values() const
    {
        std::vector<std::pair<std::string, std::optional<std::string>>> result;
        if (this->m_element_set)
        {
            result.emplace_back("elset", this->m_element_set);
        }
        return result;
    }

    std::vector<std::string> ElementOutput::get_data_lines() const
    {
        return {text::join(this->m_variables, ", ")};
    }

    std::vector<std::pair<std::string, std::optional<std::string>>> SurfaceBehavior::get_header_values() const
    {
        std::vector<std::pair<std::string, std::optional<std::string>>> result;
        result.emplace_back("pressure-overclosure", this->m_pressure_overclosure);
        return result;
    }

    std::vector<std::string> ContactInclusions::get_data_lines() const
    {
        std::vector<std::string> result;
        for (const auto &pair : this->m_pairs)
        {
            result.push_back(pair.m_first_surface + ", " + pair.m_second_surface);
        }
        return result;
    }

    std::vector<std::string> ContactPropertyAssignment::get_data_lines() const
    {
        std::vector<std::string> result;
        for (const auto &value : this->m_assignments)
        {
            result.push_back(value.m_first_surface + ", " + value.m_second_surface + ", " +
                             value.m_interaction);
        }
        return result;
    }

}  // namespace torchfea::inp
