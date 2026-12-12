#include "inp/parse.h"

#include "inp/text.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace torchfea::inp::text
{
    namespace
    {
        /// Parsed keyword options and non-comment data fields supplied to a typed decoder.
        struct KeywordData
        {
            std::string m_keyword;              ///< Uppercase keyword without the leading asterisk.
            std::vector<std::string> m_fields;  ///< Header fields including the keyword and options.
            std::vector<std::vector<std::string>> m_rows;  ///< Data fields grouped by source line.

            /// Finds a named keyword option, removing surrounding quotes.
            ///
            /// @param[in] p_name Lowercase option name.
            /// @return Option value, an empty value for a flag, or no value when absent.
            std::optional<std::string> get_optional(const std::string &p_name) const
            {
                for (size_t i = 1; i < this->m_fields.size(); ++i)
                {
                    const auto &token = this->m_fields[i];
                    const auto separator = token.find('=');
                    if (lower(trim(token.substr(0, separator))) == p_name)
                    {
                        if (separator == token.npos)
                        {
                            return "";
                        }
                        const auto value = trim(token.substr(separator + 1));
                        const auto first = value.find_first_not_of('"');
                        return first == value.npos
                                   ? ""
                                   : value.substr(first, value.find_last_not_of('"') - first + 1);
                    }
                }
                return std::nullopt;
            }

            /// Reads a keyword option with an explicit fallback.
            ///
            /// @param[in] p_name Lowercase option name.
            /// @param[in] p_default Value used when the option is absent.
            /// @return Unquoted option value or the supplied default.
            std::string get_option(const std::string &p_name, const std::string &p_default = "") const
            {
                return this->get_optional(p_name).value_or(p_default);
            }
        };

        /// Recognizes characters allowed in the original NaN payload syntax.
        ///
        /// @param[in] p_char Lowercase input character.
        /// @return True for ASCII letters, digits and underscores.
        constexpr bool is_nan_character(const char p_char)
        {
            return (p_char >= 'a' && p_char <= 'z') || (p_char >= '0' && p_char <= '9') || p_char == '_';
        }

        /// Recognizes a nonzero decimal digit in a floating-point mantissa.
        ///
        /// @param[in] p_char Input character.
        /// @return True for digits one through nine.
        constexpr bool is_nonzero_digit(const char p_char)
        {
            return p_char >= '1' && p_char <= '9';
        }

        /// Recognizes populated comma-separated fields.
        ///
        /// @param[in] p_field Trimmed input field.
        /// @return True when the field contains text.
        bool is_nonempty_field(const std::string &p_field)
        {
            return !p_field.empty();
        }

        /// Identifies the valueless model flag in a hyperelastic keyword header.
        ///
        /// @param[in] p_token Keyword option text.
        /// @return True when the option is nonempty and has no equals sign.
        bool is_hyperelastic_model(const std::string &p_token)
        {
            return !p_token.empty() && p_token.find('=') == p_token.npos;
        }

        /// Parses an Abaqus floating-point field with locale-independent exponent handling.
        ///
        /// @param[in] p_text Complete numeric field, including Fortran D exponents or special values.
        /// @return Parsed floating-point value; malformed and out-of-range fields raise
        /// std::invalid_argument.
        double parse_float(std::string p_text)
        {
            std::replace(p_text.begin(), p_text.end(), 'D', 'E');
            std::replace(p_text.begin(), p_text.end(), 'd', 'e');
            const auto text = lower(p_text);
            auto magnitude = std::string_view(text);
            const bool negative = magnitude.starts_with('-');
            if (negative || magnitude.starts_with('+'))
            {
                magnitude.remove_prefix(1);
            }
            if (magnitude.empty() || magnitude.starts_with('+') || magnitude.starts_with('-') ||
                magnitude.starts_with("0x"))
            {
                throw std::invalid_argument("Invalid floating-point field: " + p_text);
            }
            if (magnitude == "inf" || magnitude == "infinity")
            {
                return std::copysign(std::numeric_limits<double>::infinity(), negative ? -1. : 1.);
            }
            const bool nan_payload =
                magnitude.starts_with("nan(") && magnitude.ends_with(')') &&
                std::all_of(magnitude.begin() + 4, magnitude.end() - 1, is_nan_character);
            if (magnitude == "nan" || nan_payload)
            {
                return std::copysign(std::numeric_limits<double>::quiet_NaN(), negative ? -1. : 1.);
            }
            std::istringstream stream(text);
            stream.imbue(std::locale::classic());
            double value = 0.;
            stream >> std::noskipws >> value;
            // Some standard libraries set failbit for a valid subnormal value.
            if (stream.bad() || (stream.fail() && std::fpclassify(value) != FP_SUBNORMAL) ||
                stream.rdbuf()->sgetc() != std::char_traits<char>::eof() || !std::isfinite(value))
            {
                throw std::invalid_argument("Invalid floating-point field: " + p_text);
            }
            const auto mantissa = magnitude.substr(0, magnitude.find('e'));
            if (value == 0. && std::any_of(mantissa.begin(), mantissa.end(), is_nonzero_digit))
            {
                throw std::invalid_argument("Invalid floating-point field: " + p_text);
            }
            return value;
        }

        /// Parses a fixed number of consecutive floating-point fields.
        ///
        /// @tparam N Fixed number of numeric fields to parse.
        /// @param[in] p_row Split input data row.
        /// @param[in] p_start Index of the first field to convert.
        /// @return Parsed fixed-size numeric row.
        template <size_t N>
        std::array<double, N> parse_float_array(const std::vector<std::string> &p_row,
                                                const size_t p_start = 0)
        {
            std::array<double, N> values;
            for (size_t i = 0; i < N; ++i)
            {
                values[i] = parse_float(p_row.at(p_start + i));
            }
            return values;
        }

        /// Flattens data rows while retaining the order of nonempty fields.
        ///
        /// @param[in] p_rows Comma-separated data rows.
        /// @return Nonempty fields in row order.
        std::vector<std::string> get_nonempty_values(const std::vector<std::vector<std::string>> &p_rows)
        {
            std::vector<std::string> values;
            for (const auto &row : p_rows)
            {
                for (const auto &v : row)
                {
                    if (!v.empty())
                    {
                        values.push_back(v);
                    }
                }
            }
            return values;
        }

        /// Parses an integer mesh label while retaining exact 64-bit decimal labels.
        ///
        /// @param[in] p_field Decimal integer or supported floating-point label spelling.
        /// @return Parsed signed label; invalid or out-of-range labels raise std::invalid_argument.
        int64_t parse_node_label(const std::string &p_field)
        {
            auto digits = std::string_view(p_field);
            if (digits.starts_with('+') || digits.starts_with('-'))
            {
                digits.remove_prefix(1);
            }
            if (digits.find_first_not_of("0123456789") == digits.npos)
            {
                return integer(p_field);
            }
            // Some decks spell labels in floating-point or Fortran exponent notation.
            const auto label = parse_float(p_field);
            if (!std::isfinite(label) || label < -0x1p63 || label >= 0x1p63)
            {
                throw std::invalid_argument("Invalid node label: " + p_field);
            }
            return static_cast<int64_t>(label);
        }

        /// Decodes the node keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_node(const KeywordData &p_data)
        {
            if (p_data.m_rows.empty())
            {
                return nullptr;
            }
            std::vector<int64_t> labels;
            std::vector<double> coordinates;
            labels.reserve(p_data.m_rows.size());
            coordinates.reserve(3 * p_data.m_rows.size());
            for (const auto &row : p_data.m_rows)
            {
                const auto label = std::find_if(row.begin(), row.end(), is_nonempty_field);
                if (label == row.end())
                {
                    return nullptr;
                }
                labels.push_back(parse_node_label(*label));
                std::array<double, 3> xyz{};
                size_t axis = 0;
                for (auto field = label + 1; field != row.end(); ++field)
                {
                    if (!field->empty())
                    {
                        const auto value = parse_float(*field);
                        if (axis < xyz.size())
                        {
                            xyz[axis++] = value;
                        }
                    }
                }
                coordinates.insert(coordinates.end(), xyz.begin(), xyz.end());
            }
            return std::make_unique<Nodes>(torch::tensor(labels, torch::kLong),
                                           torch::tensor(coordinates, torch::kDouble).reshape({-1, 3}),
                                           p_data.get_optional("nset"));
        }

        /// Decodes the element keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_element(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            if (rows.empty())
            {
                return nullptr;
            }
            const auto type = upper(p_data.get_option("type"));
            std::optional<std::string> instance;
            std::vector<std::vector<int64_t>> entries;
            // An assembly SPRING1 block may refer to nodes of a single instance.
            if (type == "SPRING1" && rows.front().size() == 2)
            {
                const auto &target = rows.front()[1];
                if (const auto dot = target.rfind('.'); dot != std::string::npos && dot > 0)
                {
                    instance = target.substr(0, dot);
                }
            }
            std::vector<int64_t> pending;
            for (const auto &row : rows)
            {
                if (instance)
                {
                    if (row.size() != 2 || !row[1].starts_with(*instance + "."))
                    {
                        return nullptr;
                    }
                    entries.push_back({integer(row[0]), integer(row[1].substr(instance->size() + 1))});
                    continue;
                }
                for (const auto &v : row)
                {
                    if (!v.empty())
                    {
                        pending.push_back(integer(v));
                    }
                }
                if (!row.back().empty())
                {
                    entries.push_back(std::move(pending));
                    pending.clear();
                }
            }
            if (!pending.empty() || entries.empty())
            {
                return nullptr;
            }
            std::vector<int64_t> labels;
            std::vector<int64_t> connectivity;
            for (const auto &row : entries)
            {
                if (row.size() != entries.front().size())
                {
                    return nullptr;
                }
                labels.push_back(row.at(0));
                connectivity.insert(connectivity.end(), row.begin() + 1, row.end());
            }
            auto element =
                std::make_unique<Elements>(type, torch::tensor(labels, torch::kLong),
                                           torch::tensor(connectivity, torch::kLong)
                                               .reshape({int64_t(labels.size()), int64_t(entries[0].size() - 1)}),
                                           p_data.get_optional("elset"));
            element->m_node_instance = std::move(instance);
            return element;
        }

        /// Decodes the nset keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_nset(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            const auto members = get_nonempty_values(rows);
            const bool generate = p_data.get_optional("generate").has_value();
            const auto instance = p_data.get_optional("instance");
            if (p_data.m_keyword == "NSET")
            {
                return std::make_unique<NodeSet>(p_data.get_option("nset"), members, generate, instance);
            }
            else
            {
                return std::make_unique<ElementSet>(p_data.get_option("elset"), members, generate, instance);
            }
        }

        /// Decodes the surface keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_surface(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            std::vector<SurfaceEntry> entries;
            for (const auto &row : rows)
            {
                entries.push_back(
                    {row.at(0), row.size() > 1 ? row[1] : "",
                     row.size() > 2 && !row[2].empty() ? std::optional(parse_float(row[2])) : std::nullopt});
            }
            return std::make_unique<Surface>(p_data.get_option("name"),
                                             upper(p_data.get_option("type", "ELEMENT")), entries);
        }

        /// Decodes the solid section keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_solid_section(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            return std::make_unique<SolidSection>(
                p_data.get_option("elset"), p_data.get_option("material"),
                !rows.empty() && !rows[0][0].empty() ? std::optional(parse_float(rows[0][0])) : std::nullopt);
        }

        /// Decodes the part keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_part(const KeywordData &p_data)
        {
            return std::make_unique<Part>(p_data.get_option("name", "Part"));
        }

        /// Decodes the material keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_material(const KeywordData &p_data)
        {
            return std::make_unique<Material>(p_data.get_option("name", "Material"));
        }

        /// Decodes the assembly keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_assembly(const KeywordData &p_data)
        {
            return std::make_unique<Assembly>(p_data.get_option("name", "Assembly"));
        }

        /// Decodes the step keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_step(const KeywordData &p_data)
        {
            return std::make_unique<Step>(p_data.get_option("name", "Step"),
                                          upper(p_data.get_option("nlgeom", "NO")) == "YES",
                                          integer(p_data.get_option("inc", "100")));
        }

        /// Decodes the elastic keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_elastic(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            if (rows.size() != 1 || rows[0].size() != 2 ||
                upper(p_data.get_option("type", "ISOTROPIC")) != "ISOTROPIC")
            {
                return nullptr;
            }
            return std::make_unique<Elastic>(parse_float(rows[0][0]), parse_float(rows[0][1]));
        }

        /// Decodes the hyperelastic keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_hyperelastic(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            const auto &fields = p_data.m_fields;
            const auto model = std::find_if(fields.begin() + 1, fields.end(), is_hyperelastic_model);
            if (model == fields.end())
            {
                return nullptr;
            }
            std::vector<double> constants;
            for (const auto &v : get_nonempty_values(rows))
            {
                constants.push_back(parse_float(v));
            }
            return std::make_unique<Hyperelastic>(upper(*model), integer(p_data.get_option("n", "1")),
                                                  constants);
        }

        /// Decodes the density keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_density(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            if (rows.size() != 1)
            {
                return nullptr;
            }
            return std::make_unique<Density>(parse_float(rows[0][0]));
        }

        /// Decodes the instance keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_instance(const KeywordData &p_data)
        {
            auto rows = std::span(p_data.m_rows);
            std::optional<std::array<double, 3>> translation;
            std::optional<std::array<double, 7>> rotation;
            if (!rows.empty() && rows[0].size() == 3)
            {
                translation = parse_float_array<3>(rows[0]);
                rows = rows.subspan(1);
            }
            if (!rows.empty())
            {
                if (rows.size() != 1 || rows[0].size() != 7)
                {
                    return nullptr;
                }
                rotation = parse_float_array<7>(rows[0]);
            }
            return std::make_unique<Instance>(p_data.get_option("name"), p_data.get_option("part"),
                                              translation, rotation);
        }

        /// Decodes the static keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_static(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            if (rows.empty())
            {
                return nullptr;
            }
            std::vector<std::optional<double>> values;
            for (const auto &v : rows[0])
            {
                values.push_back(v.empty() ? std::nullopt : std::optional(parse_float(v)));
            }
            values.resize(4);
            return std::make_unique<Static>(
                values[0].value_or(.1), values[1].value_or(0.) == 0. ? 1. : *values[1], values[2], values[3]);
        }

        /// Decodes the boundary keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_boundary(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            std::vector<BoundaryValue> values;
            for (const auto &row : rows)
            {
                values.push_back({row.at(0), integer(row.at(1)),
                                  integer(row.size() > 2 && !row[2].empty() ? row[2] : row.at(1)),
                                  row.size() > 3 && !row[3].empty() ? parse_float(row[3]) : 0.});
            }
            return std::make_unique<Boundary>(values);
        }

        /// Decodes the cload keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_cload(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            std::vector<NodalForce> values;
            for (const auto &row : rows)
            {
                values.push_back({row.at(0), integer(row.at(1)), parse_float(row.at(2))});
            }
            return std::make_unique<ConcentratedLoad>(values);
        }

        /// Decodes the dload keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_dload(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            std::vector<DistributedForce> values;
            for (const auto &row : rows)
            {
                values.push_back({row.at(0), row.at(1), parse_float(row.at(2))});
            }
            if (p_data.m_keyword == "DLOAD")
            {
                return std::make_unique<DistributedLoad>(values);
            }
            else
            {
                return std::make_unique<SurfaceLoad>(values);
            }
        }

        /// Decodes the coupling keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_coupling(const KeywordData &p_data)
        {
            return std::make_unique<Coupling>(p_data.get_option("constraint name"),
                                              p_data.get_option("ref node"), p_data.get_option("surface"));
        }

        /// Decodes the kinematic keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_kinematic(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            if (rows.empty())
            {
                return nullptr;
            }
            return std::make_unique<Kinematic>(integer(rows[0][0]),
                                               integer(rows[0].size() > 1 ? rows[0][1] : rows[0][0]));
        }

        /// Decodes the spring keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_spring(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            if (rows.size() == 1 && !p_data.get_optional("nonlinear"))
            {
                return std::make_unique<Spring>(p_data.get_option("elset"), parse_float(rows[0][0]));
            }
            if (rows.size() == 2 && !p_data.get_optional("nonlinear"))
            {
                return std::make_unique<Spring>(
                    p_data.get_option("elset"), parse_float(rows[1][0]), integer(rows[0][0]),
                    rows[0].size() > 1 && !rows[0][1].empty() ? std::optional(integer(rows[0][1]))
                                                              : std::nullopt);
            }
            return nullptr;
        }

        /// Decodes the connector section keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_connector_section(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            if (rows.empty())
            {
                return nullptr;
            }
            return std::make_unique<ConnectorSection>(
                p_data.get_option("elset"), join(rows[0], ", "),
                rows.size() > 1 ? std::optional(rows[1][0]) : std::nullopt,
                rows.size() > 1 && rows[1].size() > 1 ? std::optional(rows[1][1]) : std::nullopt);
        }

        /// Decodes the orientation keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_orientation(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            if (rows.empty() || rows[0].size() != 6 ||
                upper(p_data.get_option("system", "RECTANGULAR")) != "RECTANGULAR")
            {
                return nullptr;
            }
            return std::make_unique<Orientation>(
                p_data.get_option("name"), parse_float_array<3>(rows[0]), parse_float_array<3>(rows[0], 3),
                rows.size() > 1 && !rows[1][0].empty() ? integer(rows[1][0]) : 1,
                rows.size() > 1 && rows[1].size() > 1 && !rows[1][1].empty() ? parse_float(rows[1][1]) : 0.);
        }

        /// Decodes the mpc keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_mpc(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            std::vector<MpcValue> values;
            for (const auto &row : rows)
            {
                values.push_back({row.at(0), {row.begin() + 1, row.end()}});
            }
            return std::make_unique<MultiPointConstraint>(values);
        }

        /// Decodes the output keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_output(const KeywordData &p_data)
        {
            const auto frequency = p_data.get_optional("frequency");
            return std::make_unique<Output>(p_data.get_optional("history") ? "HISTORY" : "FIELD",
                                            frequency ? std::optional(integer(*frequency)) : std::nullopt);
        }

        /// Decodes the node output keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_node_output(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            return std::make_unique<NodeOutput>(get_nonempty_values(rows), p_data.get_optional("nset"));
        }

        /// Decodes the element output keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_element_output(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            return std::make_unique<ElementOutput>(get_nonempty_values(rows), p_data.get_optional("elset"));
        }

        /// Decodes the surface interaction keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_surface_interaction(const KeywordData &p_data)
        {
            return std::make_unique<SurfaceInteraction>(p_data.get_option("name"));
        }

        /// Decodes the surface behavior keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_surface_behavior(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            if (!rows.empty())
            {
                return nullptr;
            }
            return std::make_unique<SurfaceBehavior>(p_data.get_option("pressure-overclosure", "HARD"));
        }

        /// Decodes the contact keyword into its typed record.
        ///
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_contact(const KeywordData &)
        {
            return std::make_unique<GeneralContact>();
        }

        /// Decodes the contact inclusions keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_contact_inclusions(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            std::vector<ContactPair> pairs;
            for (const auto &row : rows)
            {
                pairs.push_back({row[0], row.size() > 1 ? row[1] : ""});
            }
            return std::make_unique<ContactInclusions>(pairs);
        }

        /// Decodes the contact property assignment keyword into its typed record.
        ///
        /// @param[in] p_data Parsed header options and data rows.
        /// @return Owned typed record, or null when the data cannot define this record.
        std::unique_ptr<InpRecord> parse_contact_property_assignment(const KeywordData &p_data)
        {
            const auto &rows = p_data.m_rows;
            std::vector<ContactProperty> assignments;
            for (const auto &row : rows)
            {
                if (row.size() != 3)
                {
                    return nullptr;
                }
                assignments.push_back({row[0], row[1], row[2]});
            }
            return std::make_unique<ContactPropertyAssignment>(assignments);
        }

        /// Binds a recognized keyword to its typed record decoder.
        struct Decoder
        {
            std::string_view m_keyword;  ///< Uppercase keyword matched against a parsed header.
            std::unique_ptr<InpRecord> (*m_decode)(
                const KeywordData &);  ///< Typed record construction callback.
        };

        /// Original keyword dispatch table, shared by all document parses.
        constexpr Decoder decoders[]{
            {"NODE", parse_node},
            {"ELEMENT", parse_element},
            {"NSET", parse_nset},
            {"ELSET", parse_nset},
            {"SURFACE", parse_surface},
            {"SOLID SECTION", parse_solid_section},
            {"PART", parse_part},
            {"MATERIAL", parse_material},
            {"ASSEMBLY", parse_assembly},
            {"STEP", parse_step},
            {"ELASTIC", parse_elastic},
            {"HYPERELASTIC", parse_hyperelastic},
            {"DENSITY", parse_density},
            {"INSTANCE", parse_instance},
            {"STATIC", parse_static},
            {"BOUNDARY", parse_boundary},
            {"CLOAD", parse_cload},
            {"DLOAD", parse_dload},
            {"DSLOAD", parse_dload},
            {"COUPLING", parse_coupling},
            {"KINEMATIC", parse_kinematic},
            {"SPRING", parse_spring},
            {"CONNECTOR SECTION", parse_connector_section},
            {"ORIENTATION", parse_orientation},
            {"MPC", parse_mpc},
            {"OUTPUT", parse_output},
            {"NODE OUTPUT", parse_node_output},
            {"ELEMENT OUTPUT", parse_element_output},
            {"SURFACE INTERACTION", parse_surface_interaction},
            {"SURFACE BEHAVIOR", parse_surface_behavior},
            {"CONTACT", parse_contact},
            {"CONTACT INCLUSIONS", parse_contact_inclusions},
            {"CONTACT PROPERTY ASSIGNMENT", parse_contact_property_assignment},
        };

        /// Decodes a keyword and preserves unsupported or symbolic records verbatim.
        ///
        /// @param[in] p_header Complete keyword header including source line endings.
        /// @param[in] p_data Following data and comment lines.
        /// @return Typed record when decodable, otherwise an unchanged raw record.
        std::unique_ptr<InpRecord> parse_record(const std::string &p_header,
                                                const std::vector<std::string> &p_data)
        {
            auto header = p_header;
            std::erase(header, '\r');
            std::erase(header, '\n');
            KeywordData input;
            input.m_fields = _fields(trim(header).substr(1));
            input.m_keyword = upper(input.m_fields.front());
            const auto decoder = std::ranges::find(decoders, input.m_keyword, &Decoder::m_keyword);
            if (decoder != std::end(decoders))
            {
                for (const auto &line : p_data)
                {
                    const auto stripped = trim(line);
                    if (!stripped.empty() && !stripped.starts_with("**"))
                    {
                        input.m_rows.push_back(_fields(stripped));
                    }
                }
                try
                {
                    if (auto record = decoder->m_decode(input))
                    {
                        record->bind_source(p_header, p_data);
                        return record;
                    }
                }
                catch (const std::invalid_argument &)
                {
                    // A symbolic or unsupported field still belongs in the lossless document.
                }
                catch (const std::out_of_range &)
                {
                    // Keep incomplete records verbatim too.
                }
            }
            return std::make_unique<RawRecord>(input.m_keyword, p_header + join(p_data, ""));
        }

        /// Consumes one source line without copying its bytes.
        ///
        /// @param[in,out] p_input Remaining input advanced past the returned line.
        /// @return Source view including its line terminator when present.
        std::string_view read_line(std::string_view &p_input)
        {
            const auto end = p_input.find_first_of("\r\n\v\f\x1c\x1d\x1e");
            const auto size = end == p_input.npos ? p_input.size()
                                                  : end + (p_input.substr(end).starts_with("\r\n") ? 2 : 1);
            const auto line = p_input.substr(0, size);
            p_input.remove_prefix(size);
            return line;
        }

        /// Recognizes keyword lines while excluding Abaqus comments.
        ///
        /// @param[in] p_line Source line with optional surrounding whitespace.
        /// @return True when the line begins a keyword.
        bool is_keyword(const std::string_view p_line)
        {
            const auto first = p_line.find_first_not_of(" \t");
            return first != p_line.npos && p_line[first] == '*' && !p_line.substr(first).starts_with("**");
        }

        /// Attaches a record to its owning keyword block and maintains the open-block stack.
        ///
        /// @param[in,out] p_root Top-level document receiving root records.
        /// @param[in,out] p_open Currently open named blocks, updated when blocks begin or end.
        /// @param[in] p_record Owned decoded record transferred into the document.
        void add_record(RecordList &p_root, std::vector<NamedBlock *> &p_open,
                        std::unique_ptr<InpRecord> p_record)
        {
            const auto word = p_record->get_keyword();
            if (auto *block = dynamic_cast<NamedBlock *>(p_record.get()))
            {
                // INSTANCE is nested in ASSEMBLY. The other supported blocks start a model-level section.
                if (word == "INSTANCE" && !p_open.empty() && p_open.front()->get_keyword() == "ASSEMBLY")
                {
                    p_open.resize(1);
                }
                else
                {
                    p_open.clear();
                }
                auto &parent = p_open.empty() ? p_root : p_open.back()->m_content;
                block->m_end.reset();  // Preserve unclosed input. Only an actual END supplies its source.
                parent.m_records.push_back(std::move(p_record));
                p_open.push_back(block);
                return;
            }
            if (word.starts_with("END "))
            {
                for (size_t depth = p_open.size(); depth > 0; --depth)
                {
                    if (p_open[depth - 1]->get_keyword() == word.substr(4))
                    {
                        p_open[depth - 1]->m_end = std::move(p_record);
                        p_open.resize(depth - 1);
                        return;
                    }
                }
            }
            // Material has no END keyword. Preserve unknown material options in its body.
            if (!p_open.empty() && p_open.back()->get_keyword() == "MATERIAL" &&
                !dynamic_cast<RawRecord *>(p_record.get()) && word != "ELASTIC" && word != "DENSITY" &&
                word != "HYPERELASTIC")
            {
                p_open.pop_back();
            }
            auto &parent = p_open.empty() ? p_root : p_open.back()->m_content;
            parent.m_records.push_back(std::move(p_record));
        }
    }  // namespace

    RecordList parse(std::string_view p_input)
    {
        RecordList records;
        std::string preamble;
        if (p_input.starts_with("\xef\xbb\xbf"))
        {
            preamble = p_input.substr(0, 3);
            p_input.remove_prefix(3);
        }
        std::vector<NamedBlock *> open;
        auto line = read_line(p_input);
        while (!line.empty() && !is_keyword(line))
        {
            preamble += line;
            line = read_line(p_input);
        }
        if (!preamble.empty())
        {
            records.emplace<RawRecord>("", std::move(preamble));
        }
        while (!line.empty())
        {
            std::string header(line);
            line = read_line(p_input);
            while (!line.empty() && trim(header).ends_with(','))
            {
                const auto option = trim(line);
                if (option.empty() || !((option[0] >= 'a' && option[0] <= 'z') ||
                                        (option[0] >= 'A' && option[0] <= 'Z')))
                {
                    break;
                }
                header += line;
                line = read_line(p_input);
            }
            std::vector<std::string> data;
            while (!line.empty() && !is_keyword(line))
            {
                data.emplace_back(line);
                line = read_line(p_input);
            }
            add_record(records, open, parse_record(header, data));
        }
        return records;
    }
}  // namespace torchfea::inp::text
