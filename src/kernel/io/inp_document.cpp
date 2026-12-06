#include "io/inp_document.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <cctype>

namespace torchfea
{
    namespace
    {
        using Json = nlohmann::json;
        using Row = std::vector<std::string>;
        using Rows = std::vector<Row>;

        /// Strips INP whitespace while preserving the contents of quoted fields.
        std::string trim(std::string_view text)
        {
            const auto start = text.find_first_not_of(" \r\n\t\f\v");
            return start == text.npos
                       ? ""
                       : std::string(text.substr(start, text.find_last_not_of(" \r\n\t\f\v") - start + 1));
        }

        /// Normalizes ASCII keyword and option names independently of the process locale.
        std::string upper(std::string text)
        {
            for (char &c : text)
                if (c >= 'a' && c <= 'z')
                    c -= 'a' - 'A';
            return text;
        }

        /// Splits comma-delimited fields, retaining empty columns and quoted commas.
        Row fields(std::string_view line)
        {
            Row row;
            size_t begin = 0;
            bool quoted = false;
            for (size_t i = 0; i < line.size(); ++i)
            {
                if (line[i] == '"')
                    quoted = !quoted;
                if (line[i] == ',' && !quoted)
                {
                    row.push_back(trim(line.substr(begin, i - begin)));
                    begin = i + 1;
                }
            }
            row.push_back(trim(line.substr(begin)));
            return row;
        }

        /// Looks up a keyword option, distinguishing a flag from an absent option.
        Json option(const Row &header, std::string_view name, Json fallback = nullptr)
        {
            for (size_t i = 1; i < header.size(); ++i)
            {
                const std::string_view token(header[i]);
                const auto sep = token.find('=');
                if (upper(trim(token.substr(0, sep))) != name)
                    continue;
                if (sep == token.npos)
                    return "";
                auto value = trim(token.substr(sep + 1));
                const auto first = value.find_first_not_of('"');
                return first == value.npos ? ""
                                           : value.substr(first, value.find_last_not_of('"') - first + 1);
            }
            return fallback;
        }

        /// Parses an INP real, including Fortran D exponents.
        double real(std::string text)
        {
            for (char &c : text)
                if (c == 'd' || c == 'D')
                    c = 'e';
            const std::string_view s(text);
            const char *first = s.data() + (s.starts_with('+') ? 1 : 0);
            double value;
            const auto [end, error] = std::from_chars(first, s.data() + s.size(), value);
            if (error != std::errc{} || end != s.data() + s.size())
                throw std::invalid_argument("Invalid INP real");
            return value;
        }

        /// Parses a whole signed decimal label or option value.
        int64_t integer(std::string_view s)
        {
            const char *first = s.data() + (s.starts_with('+') ? 1 : 0);
            int64_t value;
            const auto [end, error] = std::from_chars(first, s.data() + s.size(), value);
            if (error != std::errc{} || end != s.data() + s.size())
                throw std::invalid_argument("Invalid INP integer");
            return value;
        }

        /// Flattens nonempty entries across physical data lines.
        Row flattened(const Rows &rows)
        {
            Row values;
            for (const auto &row : rows)
                for (const auto &value : row)
                    if (!value.empty())
                        values.push_back(value);
            return values;
        }

        /// Constructs the transport representation of one typed record.
        Json record(std::string_view type, Json args = Json::array())
        {
            return Json::array({type, std::move(args)});
        }

        /// Decodes the keyword-specific fields; unsupported layouts retain their original source.
        Json parse(const std::string &word, const Row &h, const Rows &rows)
        {
            const auto opt = [&](std::string_view key, Json fallback = nullptr) {
                return option(h, key, std::move(fallback));
            };
            const auto text = [&](std::string_view key, std::string_view fallback = "") {
                return opt(key, fallback).get<std::string>();
            };
            const auto first = [&]() -> const Row & { return rows.at(0); };
            auto data = Json::array();
            if (word == "NODE" && !rows.empty())
            {
                auto labels = Json::array();
                for (const auto &row : rows)
                {
                    auto xyz = Json::array();
                    bool label = true;
                    for (const auto &cell : row)
                    {
                        if (cell.empty())
                            continue;
                        const double value = real(cell);
                        if (label)
                        {
                            if (!std::isfinite(value) || value < -0x1p63 || value >= 0x1p63)
                                throw std::invalid_argument("Invalid node label");
                            labels.push_back(static_cast<int64_t>(value));
                            label = false;
                        }
                        else if (xyz.size() < 3)
                            xyz.push_back(value);
                    }
                    if (label)
                        throw std::invalid_argument("Missing node label");
                    while (xyz.size() < 3)
                        xyz.push_back(0.0);
                    data.push_back(std::move(xyz));
                }
                return record("Nodes", {std::move(labels), std::move(data), opt("NSET")});
            }
            if (word == "ELEMENT" && !rows.empty())
            {
                auto labels = Json::array();
                std::vector<int64_t> pending;
                for (const auto &row : rows)
                {
                    for (const auto &cell : row)
                        if (!cell.empty())
                            pending.push_back(integer(cell));
                    if (row.back().empty())
                        continue;
                    if (pending.empty() || (!data.empty() && pending.size() != data[0].size() + 1))
                        throw std::invalid_argument("Inconsistent connectivity");
                    labels.push_back(pending.front());
                    data.push_back(std::vector<int64_t>(pending.begin() + 1, pending.end()));
                    pending.clear();
                }
                if (!pending.empty() || data.empty())
                    throw std::invalid_argument("Incomplete connectivity");
                return record("Elements",
                              {upper(text("TYPE")), std::move(labels), std::move(data), opt("ELSET")});
            }
            if (word == "NSET" || word == "ELSET")
                return record(word == "NSET" ? "NodeSet" : "ElementSet",
                              {text(word), flattened(rows), !opt("GENERATE").is_null(), opt("INSTANCE")});
            if (word == "SURFACE")
            {
                for (const auto &r : rows)
                    data.push_back({r.at(0), r.size() > 1 ? r[1] : "",
                                    r.size() > 2 && !r[2].empty() ? Json(real(r[2])) : Json(nullptr)});
                return record("Surface", {text("NAME"), upper(text("TYPE", "ELEMENT")), std::move(data)});
            }
            if (word == "SOLID SECTION")
                return record("SolidSection", {text("ELSET"), text("MATERIAL"),
                                               !rows.empty() && !first()[0].empty() ? Json(real(first()[0]))
                                                                                    : Json(nullptr)});
            if (word == "PART")
                return record("PartDefinition", {text("NAME", "Part")});
            if (word == "MATERIAL")
                return record("MaterialDefinition", {text("NAME", "Material")});
            if (word == "ASSEMBLY")
                return record("AssemblyDefinition", {text("NAME", "Assembly")});
            if (word == "STEP")
                return record("StepDefinition", {text("NAME", "Step"), upper(text("NLGEOM", "NO")) == "YES",
                                                 integer(text("INC", "100"))});
            if (word == "ELASTIC" && rows.size() == 1 && first().size() == 2 &&
                upper(text("TYPE", "ISOTROPIC")) == "ISOTROPIC")
                return record("Elastic", {real(first()[0]), real(first()[1])});
            if (word == "HYPERELASTIC")
            {
                for (size_t i = 1; i < h.size(); ++i)
                    if (!h[i].empty() && h[i].find('=') == h[i].npos)
                    {
                        for (const auto &v : flattened(rows))
                            data.push_back(real(v));
                        return record("Hyperelastic",
                                      {upper(h[i]), integer(text("N", "1")), std::move(data)});
                    }
            }
            if (word == "DENSITY" && rows.size() == 1)
                return record("Density", {real(first().at(0))});
            if (word == "INSTANCE")
            {
                size_t start = 0;
                Json translation, rotation;
                if (!rows.empty() && first().size() == 3)
                {
                    for (const auto &v : first())
                        translation.push_back(real(v));
                    ++start;
                }
                if (start < rows.size())
                {
                    if (start + 1 != rows.size() || rows[start].size() != 7)
                        return record("RawRecord");
                    for (const auto &v : rows[start])
                        rotation.push_back(real(v));
                }
                return record("Instance", {text("NAME"), text("PART"), translation, rotation});
            }
            if (word == "STATIC" && !rows.empty())
            {
                for (const auto &v : first())
                    data.push_back(v.empty() ? Json(nullptr) : Json(real(v)));
                while (data.size() < 4)
                    data.push_back(nullptr);
                if (data[0].is_null())
                    data[0] = 0.1;
                if (data[1].is_null() || data[1] == 0)
                    data[1] = 1.;
                return record("Static", {data[0], data[1], data[2], data[3]});
            }
            if (word == "BOUNDARY" || word == "CLOAD" || word == "DLOAD" || word == "DSLOAD")
            {
                for (const auto &r : rows)
                {
                    if (word == "BOUNDARY")
                        data.push_back({r.at(0), integer(r.at(1)),
                                        r.size() > 2 && !r[2].empty() ? integer(r[2]) : integer(r.at(1)),
                                        r.size() > 3 && !r[3].empty() ? real(r[3]) : 0.});
                    else if (word == "CLOAD")
                        data.push_back({r.at(0), integer(r.at(1)), real(r.at(2))});
                    else
                        data.push_back({r.at(0), r.at(1), real(r.at(2))});
                }
                return record(word == "BOUNDARY" ? "Boundary"
                              : word == "CLOAD"  ? "ConcentratedLoad"
                              : word == "DLOAD"  ? "DistributedLoad"
                                                 : "SurfaceLoad",
                              {std::move(data)});
            }
            if (word == "COUPLING")
                return record("Coupling", {text("CONSTRAINT NAME"), text("REF NODE"), text("SURFACE")});
            if (word == "KINEMATIC" && !rows.empty())
                return record("Kinematic", {integer(first().at(0)),
                                            integer(first().size() > 1 ? first()[1] : first()[0])});
            if (word == "SPRING" && opt("NONLINEAR").is_null())
            {
                if (rows.size() == 1)
                    return record("Spring", {text("ELSET"), real(first().at(0))});
                if (rows.size() == 2)
                    return record("Spring",
                                  {text("ELSET"), real(rows[1].at(0)), integer(first().at(0)),
                                   first().size() > 1 && !first()[1].empty() ? Json(integer(first()[1]))
                                                                             : Json(nullptr)});
            }
            if (word == "CONNECTOR SECTION" && !rows.empty())
            {
                std::string connection;
                for (size_t i = 0; i < first().size(); ++i)
                {
                    if (i)
                        connection += ", ";
                    connection += first()[i];
                }
                return record("ConnectorSection",
                              {text("ELSET"), connection,
                               rows.size() > 1 ? Json(rows[1].at(0)) : Json(nullptr),
                               rows.size() > 1 && rows[1].size() > 1 ? Json(rows[1][1]) : Json(nullptr)});
            }
            if (word == "ORIENTATION" && !rows.empty() && first().size() == 6 &&
                upper(text("SYSTEM", "RECTANGULAR")) == "RECTANGULAR")
            {
                for (const auto &v : first())
                    data.push_back(real(v));
                return record(
                    "Orientation",
                    {text("NAME"),
                     {data[0], data[1], data[2]},
                     {data[3], data[4], data[5]},
                     rows.size() > 1 && !rows[1][0].empty() ? integer(rows[1][0]) : 1,
                     rows.size() > 1 && rows[1].size() > 1 && !rows[1][1].empty() ? real(rows[1][1]) : 0.});
            }
            if (word == "MPC")
            {
                for (const auto &r : rows)
                    data.push_back({r.at(0), Row(r.begin() + 1, r.end())});
                return record("MultiPointConstraint", {std::move(data)});
            }
            if (word == "OUTPUT")
                return record("Output", {opt("HISTORY").is_null() ? "FIELD" : "HISTORY",
                                         opt("FREQUENCY").is_null() ? Json(nullptr)
                                                                    : Json(integer(text("FREQUENCY")))});
            if (word == "NODE OUTPUT" || word == "ELEMENT OUTPUT")
                return record(word == "NODE OUTPUT" ? "NodeOutput" : "ElementOutput",
                              {flattened(rows), opt(word == "NODE OUTPUT" ? "NSET" : "ELSET")});
            if (word == "SURFACE INTERACTION")
                return record("SurfaceInteraction", {text("NAME")});
            if (word == "SURFACE BEHAVIOR" && rows.empty())
                return record("SurfaceBehavior", {text("PRESSURE-OVERCLOSURE", "HARD")});
            if (word == "CONTACT")
                return record("GeneralContact");
            if (word == "CONTACT INCLUSIONS")
            {
                for (const auto &r : rows)
                    data.push_back({r.at(0), r.size() > 1 ? r[1] : ""});
                return record("ContactInclusions", {std::move(data)});
            }
            if (word == "CONTACT PROPERTY ASSIGNMENT")
            {
                for (const auto &r : rows)
                {
                    if (r.size() != 3)
                        return record("RawRecord");
                    data.push_back(r);
                }
                return record("ContactPropertyAssignment", {std::move(data)});
            }
            return record("RawRecord");
        }

        /// Returns typed fields or an opaque record for unrecognized or nonnumeric syntax.
        Json decode_record(std::string_view header, std::string_view body)
        {
            std::string line(header);
            std::erase(line, '\r');
            std::erase(line, '\n');
            auto h = fields(trim(line).substr(1));
            const auto word = upper(h.at(0));
            Rows rows;
            while (!body.empty())
            {
                auto end = body.find_first_of("\r\n");
                const auto data = trim(body.substr(0, end));
                if (!data.empty() && !data.starts_with("**"))
                    rows.push_back(fields(data));
                if (end == body.npos)
                    break;
                body.remove_prefix(end + 1);
            }
            Json parsed;
            try
            {
                parsed = parse(word, h, rows);
            }
            catch (const std::invalid_argument &)
            {
                parsed = record("RawRecord");
            }
            catch (const std::out_of_range &)
            {
                parsed = record("RawRecord");
            }
            return Json::array({word, std::move(parsed[0]), std::move(parsed[1])});
        }

        /// Formats a record field using the INP writer's sixteen significant digits.
        std::string display(const Json &v)
        {
            if (v.is_string())
                return v.get<std::string>();
            if (v.is_number_float())
            {
                char buffer[64];
                const auto [end, error] = std::to_chars(buffer, buffer + sizeof(buffer), v.get<double>(),
                                                        std::chars_format::general, 16);
                if (error != std::errc{})
                    throw std::invalid_argument("Invalid INP real");
                return {buffer, end};
            }
            return v.dump();
        }

        /// Joins a sequence of fields into a single physical INP data line.
        std::string join(const Json &row, size_t start = 0, size_t count = SIZE_MAX)
        {
            std::string line;
            for (size_t i = start; i < row.size() && i - start < count; ++i)
            {
                if (i != start)
                    line += ", ";
                line += display(row.at(i));
            }
            return line;
        }

        /// Produces the editable record's header options and data lines.
        std::pair<Json, Row> format_record(const std::string &word, const Json &a)
        {
            Json options = Json::array();
            Row lines;
            auto opt = [&](std::string key, const Json &value) {
                options.push_back({std::move(key), value});
            };
            auto optional = [&](const char *key, size_t i) {
                if (!a.at(i).is_null())
                    opt(key, a.at(i));
            };
            auto line = [&](const Json &r) { lines.push_back(join(r)); };
            auto lower = [](std::string text) {
                for (char &c : text)
                    if (c >= 'A' && c <= 'Z')
                        c += 'a' - 'A';
                return text;
            };
            if (word == "NODE")
            {
                optional("nset", 2);
                for (size_t i = 0; i < a.at(0).size(); ++i)
                    lines.push_back(display(a[0][i]) + ", " + join(a.at(1).at(i)));
            }
            else if (word == "ELEMENT")
            {
                opt("type", a.at(0));
                optional("elset", 3);
                for (size_t i = 0; i < a.at(1).size(); ++i)
                {
                    Json entries = Json::array({a[1][i]});
                    for (const auto &node : a.at(2).at(i))
                        entries.push_back(node);
                    for (size_t j = 0; j < entries.size(); j += 16)
                        lines.push_back(join(entries, j, 16) + (j + 16 < entries.size() ? "," : ""));
                }
            }
            else if (word == "NSET" || word == "ELSET")
            {
                opt(lower(word), a.at(0));
                if (a.at(2) == true)
                    opt("generate", nullptr);
                optional("instance", 3);
                const size_t width = a[2] == true ? 3 : 16;
                for (size_t i = 0; i < a.at(1).size(); i += width)
                    lines.push_back(join(a[1], i, width));
            }
            else if (word == "SURFACE")
            {
                opt("type", a.at(1));
                opt("name", a.at(0));
                for (const auto &r : a.at(2))
                {
                    auto s = display(r.at(0));
                    if (r.at(1) != "")
                        s += ", " + display(r[1]);
                    if (!r.at(2).is_null())
                        s += ", " + display(r[2]);
                    lines.push_back(std::move(s));
                }
            }
            else if (word == "SOLID SECTION")
            {
                opt("elset", a.at(0));
                opt("material", a.at(1));
                lines.push_back(a.at(2).is_null() ? "," : display(a[2]));
            }
            else if (word == "PART" || word == "MATERIAL" || word == "ASSEMBLY" ||
                     word == "SURFACE INTERACTION")
                opt("name", a.at(0));
            else if (word == "STEP")
            {
                opt("name", a.at(0));
                opt("nlgeom", a.at(1) == true ? "YES" : "NO");
                opt("inc", display(a.at(2)));
            }
            else if (word == "ELASTIC" || word == "DENSITY" || word == "KINEMATIC")
                line(a);
            else if (word == "HYPERELASTIC")
            {
                const auto model = a.at(0).get<std::string>();
                opt(lower(model), nullptr);
                if (upper(model) == "OGDEN" || upper(model) == "POLYNOMIAL" ||
                    upper(model) == "REDUCED POLYNOMIAL")
                    opt("n", display(a.at(1)));
                for (size_t i = 0; i < a.at(2).size(); i += 8)
                    lines.push_back(join(a[2], i, 8));
            }
            else if (word == "INSTANCE")
            {
                opt("name", a.at(0));
                opt("part", a.at(1));
                if (!a.at(2).is_null())
                    line(a[2]);
                else if (!a.at(3).is_null())
                    lines.emplace_back("0, 0, 0");
                if (!a.at(3).is_null())
                    line(a[3]);
            }
            else if (word == "STATIC")
            {
                auto values = Json::array();
                for (const auto &v : a)
                    if (!v.is_null())
                        values.push_back(v);
                line(values);
            }
            else if (word == "BOUNDARY" || word == "CLOAD" || word == "DLOAD" || word == "DSLOAD" ||
                     word == "CONTACT INCLUSIONS" || word == "CONTACT PROPERTY ASSIGNMENT")
                for (const auto &r : a.at(0))
                    line(r);
            else if (word == "COUPLING")
            {
                opt("constraint name", a.at(0));
                opt("ref node", a.at(1));
                opt("surface", a.at(2));
            }
            else if (word == "SPRING")
            {
                opt("elset", a.at(0));
                auto dofs = a.at(2).is_null() ? "" : display(a[2]);
                if (!a.at(3).is_null())
                    dofs += ", " + display(a[3]);
                lines = {dofs, display(a.at(1))};
            }
            else if (word == "CONNECTOR SECTION")
            {
                opt("elset", a.at(0));
                lines.push_back(display(a.at(1)));
                if (!a.at(2).is_null())
                    lines.push_back(display(a[2]) + ", " +
                                    display(a.at(3).is_null() || a[3] == "" ? a[2] : a[3]));
            }
            else if (word == "ORIENTATION")
            {
                opt("name", a.at(0));
                opt("system", "RECTANGULAR");
                lines = {join(a.at(1)) + ", " + join(a.at(2)), display(a.at(3)) + ", " + display(a.at(4))};
            }
            else if (word == "MPC")
                for (const auto &r : a.at(0))
                    lines.push_back(display(r.at(0)) + (r.at(1).empty() ? "" : ", " + join(r[1])));
            else if (word == "OUTPUT")
            {
                opt(lower(a.at(0).get<std::string>()), nullptr);
                if (!a.at(1).is_null())
                    opt("frequency", display(a[1]));
            }
            else if (word == "NODE OUTPUT" || word == "ELEMENT OUTPUT")
            {
                optional(word == "NODE OUTPUT" ? "nset" : "elset", 1);
                line(a.at(0));
            }
            else if (word == "SURFACE BEHAVIOR")
                opt("pressure-overclosure", a.at(0));
            return {std::move(options), std::move(lines)};
        }

        /// Restores non-UTF8 source strings and nonfinite numbers represented by the caller's binding.
        void restore_fields(Json &v)
        {
            if (v.is_array())
            {
                for (auto &child : v)
                    restore_fields(child);
            }
            else if (v.is_object() && v.contains("bytes"))
            {
                const auto bytes = v.at("bytes").get<std::vector<uint8_t>>();
                v = std::string(bytes.begin(), bytes.end());
            }
            else if (v.is_object() && v.contains("float"))
                v = real(v.at("float").get<std::string>());
        }

        /// Writes JSON while preserving arbitrary INP source bytes in string fields.
        void write_fields(const Json &value, std::string &output)
        {
            if (value.is_array())
            {
                output.push_back('[');
                bool first = true;
                for (const auto &child : value)
                {
                    if (!first)
                        output.push_back(',');
                    first = false;
                    write_fields(child, output);
                }
                output.push_back(']');
            }
            else if (value.is_string())
            {
                static constexpr char hex[] = "0123456789abcdef";
                output.push_back('"');
                for (unsigned char c : value.get_ref<const std::string &>())
                {
                    if (c == '"' || c == '\\')
                        output.push_back('\\');
                    if (c < 32)
                    {
                        output += "\\u00";
                        output.push_back(hex[c >> 4]);
                        output.push_back(hex[c & 15]);
                    }
                    else
                        output.push_back(static_cast<char>(c));
                }
                output.push_back('"');
            }
            else if (value.is_number_float() && !std::isfinite(value.get<double>()))
                output += std::isnan(value.get<double>()) ? "NaN"
                          : value.get<double>() < 0       ? "-Infinity"
                                                          : "Infinity";
            else
                output += value.dump();
        }
    }

    nlohmann::json inp_keyword(std::string_view p_header, std::string_view p_body)
    {
        return decode_record(p_header, p_body);
    }

    std::string classify_inp_line(std::string_view p_text)
    {
        const auto text = trim(p_text);
        if (text.starts_with("**"))
            return R"(["comment",""])";
        if (!text.starts_with('*'))
            return R"(["data",""])";
        std::string result;
        write_fields(
            Json::array({"keyword", upper(trim(std::string_view(text).substr(1, text.find(',') - 1)))}),
            result);
        return result;
    }

    std::vector<std::array<size_t, 3>> inp_records(std::string_view p_text)
    {
        std::vector<std::array<size_t, 3>> records;
        size_t begin = p_text.starts_with("\xEF\xBB\xBF") ? 3 : 0;
        bool continuation = false;
        while (begin < p_text.size())
        {
            size_t end = p_text.find_first_of("\r\n", begin);
            if (end == std::string_view::npos)
                end = p_text.size();
            const auto line = p_text.substr(begin, end - begin);
            if (end < p_text.size() && p_text[end] == '\r')
                ++end;
            if (end < p_text.size() && p_text[end] == '\n')
                ++end;
            const auto first = line.find_first_not_of(" \t\f\v");
            const auto content = first == std::string_view::npos ? std::string_view() : line.substr(first);
            const bool keyword = content.starts_with("*") && !content.starts_with("**");
            if (keyword ||
                (continuation && !content.empty() && std::isalpha(static_cast<unsigned char>(content[0]))))
            {
                if (keyword)
                {
                    if (!records.empty())
                        records.back()[2] = begin;
                    records.push_back({begin, end, p_text.size()});
                }
                else
                    records.back()[1] = end;
                continuation = content[content.find_last_not_of(" \t\f\v")] == ',';
            }
            else
                continuation = false;
            begin = end;
        }
        return records;
    }

    std::string parse_inp_document(std::string_view p_text)
    {
        std::string out = "[";
        for (const auto &[start, middle, end] : inp_records(p_text))
        {
            if (out.size() > 1)
                out.push_back(',');
            const auto typed =
                decode_record(p_text.substr(start, middle - start), p_text.substr(middle, end - middle));
            write_fields(Json::array({start, middle, end, typed[0], typed[1], typed[2]}), out);
        }
        out.push_back(']');
        return out;
    }
    std::string format_inp_record(std::string_view p_document, int p_mode)
    {
        auto input = Json::parse(p_document);
        restore_fields(input);
        const auto word = input.at(0).get<std::string>();
        auto [options, lines] = format_record(word, input.at(1));
        std::string out;
        if (p_mode == 0)
        {
            write_fields(options, out);
            return out;
        }
        if (p_mode == 1)
        {
            write_fields(lines, out);
            return out;
        }
        if (p_mode != 2 && p_mode != 3)
            throw std::invalid_argument("Invalid INP output mode");
        auto header = input.at(2).get<std::string>();
        const std::string newline = header.find("\r\n") != header.npos ? "\r\n" : "\n";
        std::string rendered = "*" + word;
        for (const auto &pair : options)
        {
            rendered += ", " + display(pair[0]);
            if (!pair[1].is_null())
            {
                auto value = display(pair[1]);
                rendered += "=" + (value.find(',') == value.npos ? value : "\"" + value + "\"");
            }
        }
        std::erase(header, '\r');
        std::erase(header, '\n');
        if (!header.empty())
        {
            auto tokens = fields(trim(header).substr(1));
            const auto known = input.at(3).get<Row>();
            for (size_t i = 1; i < tokens.size(); ++i)
            {
                const auto name = upper(trim(tokens[i].substr(0, tokens[i].find('='))));
                if (std::none_of(known.begin(), known.end(), [&](const auto &k) { return upper(k) == name; }))
                    rendered += ", " + tokens[i];
            }
        }
        rendered += newline;
        for (const auto &line : lines)
            rendered += line + newline;
        if (p_mode == 3)
        {
            if (!header.empty() && rendered == input.at(4).get_ref<const std::string &>())
            {
                rendered = display(input.at(2));
                for (const auto &line : input.at(5))
                    rendered += display(line);
            }
            else
                for (const auto &line : input.at(5))
                {
                    auto text = display(line);
                    if (trim(text).starts_with("**"))
                        rendered += text;
                }
        }
        write_fields(rendered, out);
        return out;
    }

    std::string export_inp_part(std::string_view p_fields)
    {
        auto input = Json::parse(p_fields);
        restore_fields(input);
        std::string text = "** Generated by torchfea Part.export_inp\n";
        const auto emit = [&](const std::string &keyword, const Json &args) {
            const auto [options, lines] = format_record(keyword, args);
            text += "*" + keyword;
            for (const auto &o : options)
            {
                text += ", " + display(o[0]);
                if (!o[1].is_null())
                {
                    const auto value = display(o[1]);
                    text += "=" + (value.find(',') == value.npos ? value : "\"" + value + "\"");
                }
            }
            text += "\n";
            for (const auto &line : lines)
                text += line + "\n";
        };
        emit("PART", Json::array({input.at(0)}));
        Json node_ids = Json::array();
        for (size_t i = 0; i < input.at(1).size(); ++i)
            node_ids.push_back(i + 1);
        emit("NODE", {std::move(node_ids), input[1], nullptr});
        for (auto &block : input.at(2))
        {
            for (auto &id : block.at(1))
                id = id.get<int64_t>() + 1;
            for (auto &row : block.at(2))
                for (auto &id : row)
                    id = id.get<int64_t>() + 1;
            emit("ELEMENT", {block[0], block[1], block[2], nullptr});
        }
        for (size_t kind : {3, 4})
        {
            for (auto &set : input.at(kind))
            {
                auto &ids = set.at(1);
                if (ids.empty())
                    continue;
                std::sort(ids.begin(), ids.end());
                for (auto &id : ids)
                    id = std::to_string(id.get<int64_t>() + 1);
                emit(kind == 3 ? "NSET" : "ELSET", {set.at(0), ids, false, nullptr});
            }
        }
        for (const auto &surface : input.at(5))
        {
            if (surface.at(1).empty())
                continue;
            auto faces = Json::array();
            for (const auto &entry : surface[1])
                for (const auto &id : entry.at(0))
                    faces.push_back({std::to_string(id.get<int64_t>() + 1),
                                     "S" + std::to_string(entry.at(1).get<int64_t>() + 1), nullptr});
            emit("SURFACE", {surface.at(0), "ELEMENT", std::move(faces)});
        }
        text += "*END PART\n";
        std::string output;
        write_fields(text, output);
        return output;
    }
}
