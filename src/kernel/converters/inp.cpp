#include "converters/inp.h"
#include "io/inp_records.h"
#include "model/elements/reference_cell.h"
#include <algorithm>
#include <cmath>
#include <cctype>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace torchfea
{
    namespace
    {
        /// Strips whitespace from an INP token.
        /// @param[in] p_text Text field from the input deck.
        /// @return Trimmed token.
        std::string trim(std::string p_text)
        {
            auto first = p_text.find_first_not_of(" \t\r\n");
            return first == p_text.npos
                       ? ""
                       : p_text.substr(first, p_text.find_last_not_of(" \t\r\n") - first + 1);
        }
        /// Folds a keyword to lowercase.
        /// @param[in] p_text Text field from the input deck.
        /// @return Normalized keyword.
        std::string lower(std::string p_text)
        {
            for (char &character : p_text)
            {
                character = static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
            }
            return p_text;
        }
        /// Splits a comma-separated record.
        /// @param[in] p_line Comma-separated INP record.
        /// @return Nonempty trimmed fields.
        std::vector<std::string> fields(const std::string &p_line)
        {
            std::vector<std::string> result;
            std::istringstream row(p_line);
            for (std::string field; std::getline(row, field, ',');)
            {
                field = trim(field);
                if (!field.empty())
                {
                    result.push_back(field);
                }
            }
            return result;
        }
        /// Parses a positive mesh label.
        /// @param[in] p_text Text field from the input deck.
        /// @return Integer label.
        int integer(const std::string &p_text)
        {
            size_t end;
            const int label = std::stoi(p_text, &end);
            if (end != p_text.size() || label < 1)
            {
                throw std::invalid_argument("Expected a positive INP label: " + p_text);
            }
            return label;
        }
        using Sets = std::map<std::string, std::vector<int>>;
    } // namespace
    Part part_from_inp(const FeaInp &p_input)
    {
        Part part;
        Sets nsets, elsets;
        std::unordered_map<int, int> node_rows, element_rows;
        std::map<std::string, std::vector<std::pair<std::string, int>>> surfaces;
        std::vector<std::pair<std::string, std::string>> sections;
        struct Material
        {
            ElementBlock::Material m_law;
            double m_first, m_second, m_source_first, m_source_second;
        };
        std::map<std::string, Material> materials;
        std::map<std::string, double> densities;
        std::vector<std::pair<std::string, size_t>> cells;
        std::vector<int> pending_element;
        std::string keyword, set, surface, material, element_type;
        size_t width = 0;
        bool in_part = false, generate = false, neo = false;
        std::istringstream file(p_input.m_text);
        size_t line_no = 0;
        try
        {
            for (std::string line; std::getline(file, line);)
            {
                ++line_no;
                line = trim(line);
                if (line.empty() || line.starts_with("**"))
                {
                    continue;
                }
                if (line.front() == '*')
                {
                    if (!pending_element.empty())
                        throw std::invalid_argument("Incomplete element connectivity");
                    const auto tokens = fields(line.substr(1));
                    keyword = lower(tokens.at(0));
                    std::map<std::string, std::string> options;
                    for (size_t index = 1; index < tokens.size(); ++index)
                    {
                        const auto separator = tokens[index].find('=');
                        options[lower(trim(tokens[index].substr(0, separator)))] =
                            separator == tokens[index].npos ? "" : trim(tokens[index].substr(separator + 1));
                    }
                    if (keyword == "part")
                    {
                        if (!part.m_name.empty())
                        {
                            throw std::invalid_argument("Only one part is supported");
                        }
                        in_part = true;
                        part.m_name = options.at("name");
                    }
                    else if (keyword == "end part")
                    {
                        in_part = false;
                    }
                    else if (keyword == "material")
                    {
                        material = options.at("name");
                    }
                    else if (keyword == "hyperelastic")
                    {
                        neo = options.contains("neo hooke");
                    }
                    else if (in_part)
                    {
                        if (keyword == "element")
                        {
                            element_type = options.at("type");
                            std::transform(element_type.begin(), element_type.end(), element_type.begin(),
                                           [](unsigned char p_letter) { return std::toupper(p_letter); });
                            const auto &rule = reference_cell(element_type);
                            if (rule.m_dimension != 3)
                                throw std::invalid_argument("Expected a solid element");
                            width = rule.m_coefficients.size();
                        }
                        if (keyword == "node" || keyword == "nset")
                        {
                            set = options["nset"];
                        }
                        if (keyword == "element" || keyword == "elset")
                        {
                            set = options["elset"];
                        }
                        generate = options.contains("generate");
                        if (keyword == "surface")
                        {
                            if (options.contains("type") && lower(options["type"]) != "element")
                            {
                                throw std::invalid_argument("Expected an element surface");
                            }
                            surface = options.at("name");
                        }
                        if (keyword == "solid section")
                        {
                            sections.emplace_back(options.at("elset"), options.at("material"));
                        }
                    }
                    continue;
                }
                if (!in_part && keyword != "hyperelastic" && keyword != "elastic" && keyword != "density")
                {
                    continue;
                }
                const auto tokens = fields(line);
                if (keyword == "hyperelastic" && neo)
                {
                    const double mu = static_cast<float>(2 * std::stod(tokens.at(0)));
                    const double kappa = static_cast<float>(2 / std::stod(tokens.at(1)));
                    if (!(mu > 0 && kappa > 0 && std::isfinite(mu) && std::isfinite(kappa)))
                        throw std::invalid_argument("Invalid Neo-Hookean constants for " + material);
                    materials[material] = {ElementBlock::Material::neo_hookean, mu, kappa, mu, kappa};
                }
                else if (keyword == "density")
                    densities[material] = std::stod(tokens.at(0));
                else if (keyword == "elastic")
                {
                    const double young = std::stod(tokens.at(0)), nu = std::stod(tokens.at(1));
                    materials[material] = {ElementBlock::Material::linear_elastic,
                                           young * nu / ((1 + nu) * (1 - 2 * nu)), young / (2 * (1 + nu)),
                                           young, nu};
                }
                else if (in_part && keyword == "node")
                {
                    if (tokens.size() != 4)
                    {
                        throw std::invalid_argument("Expected a 3D node");
                    }
                    int id = integer(tokens[0]);
                    if (part.m_nodes.size() >= size_t(INT32_MAX) / 3)
                    {
                        throw std::length_error("Mesh exceeds 32-bit DOF indexing");
                    }
                    if (!node_rows.emplace(id, part.m_nodes.size()).second)
                    {
                        throw std::invalid_argument("Duplicate node");
                    }
                    part.m_nodes.push_back(
                        {std::stod(tokens[1]), std::stod(tokens[2]), std::stod(tokens[3])});
                    if (!set.empty())
                    {
                        nsets[set].push_back(id);
                    }
                }
                else if (in_part && keyword == "element")
                {
                    for (const auto &field : tokens)
                        pending_element.push_back(integer(field));
                    if (pending_element.size() <= width && line.back() == ',')
                        continue;
                    if (pending_element.size() != width + 1)
                        throw std::invalid_argument("Incorrect node count for " + element_type);
                    const int id = pending_element.front();
                    if (!element_rows.emplace(id, cells.size()).second)
                        throw std::invalid_argument("Duplicate element");
                    auto &indices = part.m_cells[element_type];
                    part.m_labels[element_type].push_back(id - 1);
                    cells.emplace_back(element_type, indices.size());
                    indices.insert(indices.end(), pending_element.begin() + 1, pending_element.end());
                    pending_element.clear();
                    if (!set.empty())
                    {
                        elsets[set].push_back(id);
                    }
                }
                else if (in_part && (keyword == "nset" || keyword == "elset"))
                {
                    auto &ids = (keyword == "nset" ? nsets : elsets)[set];
                    if (generate)
                    {
                        if (tokens.size() != 3)
                        {
                            throw std::invalid_argument("Expected first,last,step");
                        }
                        const int last = integer(tokens[1]), step = integer(tokens[2]);
                        for (int64_t index = integer(tokens[0]); index <= last; index += step)
                        {
                            ids.push_back(static_cast<int>(index));
                        }
                    }
                    else
                    {
                        for (auto &label : tokens)
                        {
                            ids.push_back(integer(label));
                        }
                    }
                }
                else if (in_part && keyword == "surface")
                {
                    auto face = lower(tokens.at(1));
                    if (face.size() != 2 || face[0] != 's' || face[1] < '1' || face[1] > '6')
                    {
                        throw std::invalid_argument("Invalid solid face " + face);
                    }
                    surfaces[surface].emplace_back(tokens[0], face[1] - '1');
                }
            }
            if (!pending_element.empty() || part.m_nodes.empty() || cells.empty())
                throw std::invalid_argument("Incomplete solid mesh");
            for (auto &[type, indices] : part.m_cells)
                for (auto &id : indices)
                    id = node_rows.at(id);
            for (auto &[name, ids] : nsets)
            {
                auto &rows = part.m_node_sets[name];
                std::set<int> unique(ids.begin(), ids.end());
                for (auto id : unique)
                {
                    rows.push_back(node_rows.at(id));
                }
            }
            for (auto &[name, entries] : surfaces)
            {
                for (auto &[target, side] : entries)
                {
                    auto add = [&](int p_id) {
                        const auto &[type, start] = cells.at(element_rows.at(p_id));
                        const auto &indices = part.m_cells.at(type);
                        const auto &face = reference_cell(type).m_faces.at(side);
                        auto &surface_rows = part.m_surface_cells[name][face.size()];
                        for (int local : face)
                            surface_rows.push_back(indices[start + local]);
                        const auto &triangles = reference_cell(surface_name(face.size())).m_faces;
                        for (const auto &tri : triangles)
                            part.m_surfaces[name].push_back({indices[start + face[tri[0]]],
                                                             indices[start + face[tri[1]]],
                                                             indices[start + face[tri[2]]]});
                    };
                    if (elsets.contains(target))
                    {
                        for (auto id : elsets.at(target))
                        {
                            add(id);
                        }
                    }
                    else
                    {
                        add(integer(target));
                    }
                }
            }
            std::vector<std::optional<Material>> assigned(cells.size());
            for (size_t section = 0; section < sections.size(); ++section)
            {
                const auto &[region, name] = sections[section];
                const auto &law = materials.at(name);
                std::map<std::string, std::vector<int32_t>> rows;
                for (auto label : elsets.at(region))
                {
                    const auto index = element_rows.at(label);
                    if (assigned[index])
                        throw std::invalid_argument("Overlapping solid sections in " + part.m_name);
                    assigned[index] = law;
                    const auto &[type, start] = cells[index];
                    const auto local = start / reference_cell(type).m_coefficients.size();
                    rows[type].push_back(local);
                    auto &density = part.m_densities[type];
                    density.resize(part.m_labels.at(type).size());
                    density[local] = densities[name];
                }
                for (auto &[type, selected] : rows)
                {
                    std::sort(selected.begin(), selected.end());
                    const bool linear = law.m_law == ElementBlock::Material::linear_elastic;
                    const auto dtype = linear ? at::kDouble : at::kFloat;
                    part.m_regions[type].push_back({"material-" + std::to_string(section),
                                                    linear ? "LinearElastic" : "NeoHookean",
                                                    std::move(selected),
                                                    {at::tensor({law.m_source_first}, dtype),
                                                     at::tensor({law.m_source_second}, dtype)}});
                }
            }
            std::map<std::pair<std::string, ElementBlock::Material>, size_t> groups;
            for (size_t row = 0; row < assigned.size(); ++row)
            {
                if (!assigned[row])
                    throw std::invalid_argument("Missing solid section");
                const auto &law = *assigned[row];
                const auto &[type, start] = cells[row];
                const auto [group, added] =
                    groups.try_emplace(std::make_pair(type, law.m_law), part.m_element_blocks.size());
                if (added)
                {
                    auto &block = part.m_element_blocks.emplace_back();
                    block.m_type = type;
                    block.m_material = law.m_law;
                }
                auto &block = part.m_element_blocks[group->second];
                const auto first = part.m_cells.at(type).begin() + start;
                block.m_indices.insert(block.m_indices.end(), first,
                                       first + reference_cell(type).m_coefficients.size());
                block.m_first_parameter.push_back(law.m_first);
                block.m_second_parameter.push_back(law.m_second);
            }
        }
        catch (const std::exception &error)
        {
            throw std::runtime_error("INP line " + std::to_string(line_no) + " (" + keyword +
                                     "): " + error.what());
        }
        return part;
    }
    std::vector<Part> parts_from_inp(const FeaInp &p_input)
    {
        std::vector<std::pair<size_t, size_t>> ranges;
        std::optional<size_t> start;
        const auto &text = p_input.m_text;
        for (const auto &[begin, data, end] : inp_records(text))
        {
            const auto header = trim(text.substr(begin, data - begin));
            const auto keyword = lower(trim(header.substr(0, header.find_first_of(",\r\n"))));
            if (keyword == "*part")
            {
                if (start)
                    throw std::invalid_argument("Nested INP parts");
                start = begin;
            }
            else if (keyword == "*end part" && start)
            {
                ranges.emplace_back(*start, end);
                start.reset();
            }
        }
        std::vector<Part> parts;
        if (ranges.size() <= 1)
        {
            parts.push_back(part_from_inp(p_input));
            return parts;
        }
        std::string shared;
        size_t previous = 0;
        for (const auto &[begin, end] : ranges)
        {
            shared.append(text, previous, begin - previous);
            previous = end;
        }
        shared.append(text, previous);
        for (const auto &[begin, end] : ranges)
            parts.push_back(part_from_inp({text.substr(begin, end - begin) + "\n" + shared}));
        std::sort(parts.begin(), parts.end(), [](const Part &p_left, const Part &p_right) {
            return p_left.m_name < p_right.m_name;
        });
        return parts;
    }
} // namespace torchfea
