#include "inp/records.h"

#include "detail/inp_text.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace torchfea::inp
{
    int64_t detail::integer(const std::string &p_text)
    {
        int64_t value;
        const char *start = p_text.data();
        const char *end = start + p_text.size();
        if (start != end && *start == '+')
        {
            ++start;
        }
        const auto result = std::from_chars(start, end, value);
        if (result.ec != std::errc{} || result.ptr != end)
        {
            throw std::invalid_argument("Invalid integer field: " + p_text);
        }
        return value;
    }

    namespace
    {
        std::optional<std::string> _option(const std::vector<std::string> &p_fields,
                                           const std::string &p_name,
                                           std::optional<std::string> p_default = {})
        {
            for (size_t i = 1; i < p_fields.size(); ++i)
            {
                const auto &token = p_fields[i];
                const auto separator = token.find('=');
                if (detail::lower(detail::trim(token.substr(0, separator))) == p_name)
                {
                    if (separator == token.npos)
                    {
                        return "";
                    }
                    const auto value = detail::trim(token.substr(separator + 1));
                    const auto first = value.find_first_not_of('"');
                    return first == value.npos ? ""
                                               : value.substr(first, value.find_last_not_of('"') - first + 1);
                }
            }
            return p_default;
        }

        double _float(std::string p_text)
        {
            std::replace(p_text.begin(), p_text.end(), 'D', 'E');
            std::replace(p_text.begin(), p_text.end(), 'd', 'e');
            const auto text = detail::lower(p_text);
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
            const bool nan_payload = magnitude.starts_with("nan(") && magnitude.ends_with(')') &&
                std::all_of(magnitude.begin() + 4, magnitude.end() - 1, [](const char p_char) {
                    return (p_char >= 'a' && p_char <= 'z') || (p_char >= '0' && p_char <= '9') ||
                           p_char == '_';
                });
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
            if (value == 0. && std::any_of(mantissa.begin(), mantissa.end(), [](const char p_char) {
                    return p_char >= '1' && p_char <= '9';
                }))
            {
                throw std::invalid_argument("Invalid floating-point field: " + p_text);
            }
            return value;
        }

        template <size_t N>
        std::array<double, N> float_array(const std::vector<std::string> &p_row, const size_t p_start = 0)
        {
            std::array<double, N> values;
            for (size_t i = 0; i < N; ++i)
            {
                values[i] = _float(p_row.at(p_start + i));
            }
            return values;
        }

        std::vector<std::string> nonempty_values(const std::vector<std::vector<std::string>> &p_rows)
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
    } // namespace

    std::shared_ptr<InpRecord> _parse_record(const std::string &p_header,
                                             const std::vector<std::string> &p_data)
    {
        auto header = p_header;
        std::erase(header, '\r');
        std::erase(header, '\n');
        const auto fields = _fields(detail::trim(header).substr(1));
        const auto word = detail::upper(fields.at(0));
        std::vector<std::vector<std::string>> rows;
        for (const auto &line : p_data)
        {
            const auto stripped = detail::trim(line);
            if (!stripped.empty() && !stripped.starts_with("**"))
            {
                rows.push_back(_fields(stripped));
            }
        }
        const auto raw = [&]() {
            return std::make_shared<RawRecord>(word, p_header + detail::join(p_data, ""));
        };
        const auto option = [&](const std::string &p_name, const std::string &p_default = "") {
            return _option(fields, p_name, p_default).value();
        };
        std::shared_ptr<InpRecord> record;
        try
        {
            if (word == "NODE" && !rows.empty())
            {
                std::vector<int64_t> labels;
                std::vector<double> coordinates;
                for (const auto &row : rows)
                {
                    std::vector<double> numbers;
                    for (const auto &v : row)
                    {
                        if (!v.empty())
                        {
                            numbers.push_back(_float(v));
                        }
                    }
                    const auto label = numbers.at(0);
                    if (!std::isfinite(label) || label < -0x1p63 || label >= 0x1p63)
                    {
                        return raw();
                    }
                    labels.push_back(static_cast<int64_t>(label));
                    numbers.resize(4, 0.);
                    coordinates.insert(coordinates.end(), numbers.begin() + 1, numbers.end());
                }
                record = std::make_shared<Nodes>(torch::tensor(labels, torch::kLong),
                                                 torch::tensor(coordinates, torch::kDouble).reshape({-1, 3}),
                                                 _option(fields, "nset"));
            }
            else if (word == "ELEMENT" && !rows.empty())
            {
                std::vector<std::vector<int64_t>> entries;
                std::vector<int64_t> pending;
                for (const auto &row : rows)
                {
                    for (const auto &v : row)
                    {
                        if (!v.empty())
                        {
                            pending.push_back(detail::integer(v));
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
                    return raw();
                }
                std::vector<int64_t> labels;
                std::vector<int64_t> connectivity;
                for (const auto &row : entries)
                {
                    if (row.size() != entries.front().size())
                    {
                        return raw();
                    }
                    labels.push_back(row.at(0));
                    connectivity.insert(connectivity.end(), row.begin() + 1, row.end());
                }
                record = std::make_shared<Elements>(
                    detail::upper(option("type")), torch::tensor(labels, torch::kLong),
                    torch::tensor(connectivity, torch::kLong)
                        .reshape({int64_t(labels.size()), int64_t(entries[0].size() - 1)}),
                    _option(fields, "elset"));
            }
            else if (word == "NSET" || word == "ELSET")
            {
                const auto members = nonempty_values(rows);
                const bool generate = _option(fields, "generate").has_value();
                const auto instance = _option(fields, "instance");
                if (word == "NSET")
                {
                    record = std::make_shared<NodeSet>(option("nset"), members, generate, instance);
                }
                else
                {
                    record = std::make_shared<ElementSet>(option("elset"), members, generate, instance);
                }
            }
            else if (word == "SURFACE")
            {
                std::vector<SurfaceEntry> entries;
                for (const auto &row : rows)
                {
                    entries.push_back(
                        {row.at(0), row.size() > 1 ? row[1] : "",
                         row.size() > 2 && !row[2].empty() ? std::optional(_float(row[2])) : std::nullopt});
                }
                record = std::make_shared<Surface>(option("name"), detail::upper(option("type", "ELEMENT")),
                                                   entries);
            }
            else if (word == "SOLID SECTION")
            {
                record = std::make_shared<SolidSection>(
                    option("elset"), option("material"),
                    !rows.empty() && !rows[0][0].empty() ? std::optional(_float(rows[0][0])) : std::nullopt);
            }
            else if (word == "PART")
            {
                record = std::make_shared<PartDefinition>(option("name", "Part"));
            }
            else if (word == "MATERIAL")
            {
                record = std::make_shared<MaterialDefinition>(option("name", "Material"));
            }
            else if (word == "ASSEMBLY")
            {
                record = std::make_shared<AssemblyDefinition>(option("name", "Assembly"));
            }
            else if (word == "STEP")
            {
                record = std::make_shared<StepDefinition>(option("name", "Step"),
                                                          detail::upper(option("nlgeom", "NO")) == "YES",
                                                          detail::integer(option("inc", "100")));
            }
            else if (word == "ELASTIC" && rows.size() == 1 && rows[0].size() == 2 &&
                     detail::upper(option("type", "ISOTROPIC")) == "ISOTROPIC")
            {
                record = std::make_shared<Elastic>(_float(rows[0][0]), _float(rows[0][1]));
            }
            else if (word == "HYPERELASTIC")
            {
                const auto model = std::find_if(fields.begin() + 1, fields.end(), [](const auto &p_token) {
                    return !p_token.empty() && p_token.find('=') == p_token.npos;
                });
                if (model == fields.end())
                {
                    return raw();
                }
                std::vector<double> constants;
                for (const auto &v : nonempty_values(rows))
                {
                    constants.push_back(_float(v));
                }
                record = std::make_shared<Hyperelastic>(detail::upper(*model),
                                                        detail::integer(option("n", "1")), constants);
            }
            else if (word == "DENSITY" && rows.size() == 1)
            {
                record = std::make_shared<Density>(_float(rows[0][0]));
            }
            else if (word == "INSTANCE")
            {
                std::optional<std::array<double, 3>> translation;
                std::optional<std::array<double, 7>> rotation;
                if (!rows.empty() && rows[0].size() == 3)
                {
                    translation = float_array<3>(rows[0]);
                    rows.erase(rows.begin());
                }
                if (!rows.empty())
                {
                    if (rows.size() != 1 || rows[0].size() != 7)
                    {
                        return raw();
                    }
                    rotation = float_array<7>(rows[0]);
                }
                record = std::make_shared<Instance>(option("name"), option("part"), translation, rotation);
            }
            else if (word == "STATIC" && !rows.empty())
            {
                std::vector<std::optional<double>> values;
                for (const auto &v : rows[0])
                {
                    values.push_back(v.empty() ? std::nullopt : std::optional(_float(v)));
                }
                values.resize(4);
                record = std::make_shared<Static>(values[0].value_or(.1),
                                                  values[1].value_or(0.) == 0. ? 1. : *values[1], values[2],
                                                  values[3]);
            }
            else if (word == "BOUNDARY")
            {
                std::vector<BoundaryValue> values;
                for (const auto &row : rows)
                {
                    values.push_back({row.at(0), detail::integer(row.at(1)),
                                      detail::integer(row.size() > 2 && !row[2].empty() ? row[2] : row.at(1)),
                                      row.size() > 3 && !row[3].empty() ? _float(row[3]) : 0.});
                }
                record = std::make_shared<Boundary>(values);
            }
            else if (word == "CLOAD")
            {
                std::vector<NodalForce> values;
                for (const auto &row : rows)
                {
                    values.push_back({row.at(0), detail::integer(row.at(1)), _float(row.at(2))});
                }
                record = std::make_shared<ConcentratedLoad>(values);
            }
            else if (word == "DLOAD" || word == "DSLOAD")
            {
                std::vector<DistributedForce> values;
                for (const auto &row : rows)
                {
                    values.push_back({row.at(0), row.at(1), _float(row.at(2))});
                }
                if (word == "DLOAD")
                {
                    record = std::make_shared<DistributedLoad>(values);
                }
                else
                {
                    record = std::make_shared<SurfaceLoad>(values);
                }
            }
            else if (word == "COUPLING")
            {
                record = std::make_shared<Coupling>(option("constraint name"), option("ref node"),
                                                    option("surface"));
            }
            else if (word == "KINEMATIC" && !rows.empty())
            {
                record = std::make_shared<Kinematic>(
                    detail::integer(rows[0][0]),
                    detail::integer(rows[0].size() > 1 ? rows[0][1] : rows[0][0]));
            }
            else if (word == "SPRING" && rows.size() == 1 && !_option(fields, "nonlinear"))
            {
                record = std::make_shared<Spring>(option("elset"), _float(rows[0][0]));
            }
            else if (word == "SPRING" && rows.size() == 2 && !_option(fields, "nonlinear"))
            {
                record = std::make_shared<Spring>(
                    option("elset"), _float(rows[1][0]), detail::integer(rows[0][0]),
                    rows[0].size() > 1 && !rows[0][1].empty() ? std::optional(detail::integer(rows[0][1]))
                                                              : std::nullopt);
            }
            else if (word == "CONNECTOR SECTION" && !rows.empty())
            {
                record = std::make_shared<ConnectorSection>(
                    option("elset"), detail::join(rows[0], ", "),
                    rows.size() > 1 ? std::optional(rows[1][0]) : std::nullopt,
                    rows.size() > 1 && rows[1].size() > 1 ? std::optional(rows[1][1]) : std::nullopt);
            }
            else if (word == "ORIENTATION" && !rows.empty() && rows[0].size() == 6 &&
                     detail::upper(option("system", "RECTANGULAR")) == "RECTANGULAR")
            {
                record = std::make_shared<Orientation>(
                    option("name"), float_array<3>(rows[0]), float_array<3>(rows[0], 3),
                    rows.size() > 1 && !rows[1][0].empty() ? detail::integer(rows[1][0]) : 1,
                    rows.size() > 1 && rows[1].size() > 1 && !rows[1][1].empty() ? _float(rows[1][1]) : 0.);
            }
            else if (word == "MPC")
            {
                std::vector<MpcValue> values;
                for (const auto &row : rows)
                {
                    values.push_back({row.at(0), {row.begin() + 1, row.end()}});
                }
                record = std::make_shared<MultiPointConstraint>(values);
            }
            else if (word == "OUTPUT")
            {
                const auto frequency = _option(fields, "frequency");
                record = std::make_shared<Output>(_option(fields, "history") ? "HISTORY" : "FIELD",
                                                  frequency ? std::optional(detail::integer(*frequency))
                                                            : std::nullopt);
            }
            else if (word == "NODE OUTPUT")
            {
                record = std::make_shared<NodeOutput>(nonempty_values(rows), _option(fields, "nset"));
            }
            else if (word == "ELEMENT OUTPUT")
            {
                record = std::make_shared<ElementOutput>(nonempty_values(rows), _option(fields, "elset"));
            }
            else if (word == "SURFACE INTERACTION")
            {
                record = std::make_shared<SurfaceInteraction>(option("name"));
            }
            else if (word == "SURFACE BEHAVIOR" && rows.empty())
            {
                record = std::make_shared<SurfaceBehavior>(option("pressure-overclosure", "HARD"));
            }
            else if (word == "CONTACT")
            {
                record = std::make_shared<GeneralContact>();
            }
            else if (word == "CONTACT INCLUSIONS")
            {
                std::vector<ContactPair> pairs;
                for (const auto &row : rows)
                {
                    pairs.push_back({row[0], row.size() > 1 ? row[1] : ""});
                }
                record = std::make_shared<ContactInclusions>(pairs);
            }
            else if (word == "CONTACT PROPERTY ASSIGNMENT")
            {
                std::vector<ContactProperty> assignments;
                for (const auto &row : rows)
                {
                    if (row.size() != 3)
                    {
                        return raw();
                    }
                    assignments.push_back({row[0], row[1], row[2]});
                }
                record = std::make_shared<ContactPropertyAssignment>(assignments);
            }
            else
            {
                return raw();
            }
            record->bind_source(p_header, p_data);
            return record;
        }
        catch (const std::invalid_argument &)
        {
            return raw();
        }
        catch (const std::out_of_range &)
        {
            return raw();
        }
    }
} // namespace torchfea::inp
