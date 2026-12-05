#include "converters/inp.h"
#include <algorithm>
#include <cmath>
#include <cctype>
#include <limits>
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
        std::map<std::string, std::pair<double, double>> materials;
        std::string keyword, set, surface, material;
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
                    const auto tokens = fields(line.substr(1));
                    keyword = lower(tokens.at(0));
                    std::map<std::string, std::string> options;
                    for (size_t index = 1; index < tokens.size(); ++index)
                    {
                        const auto separator = tokens[index].find('=');
                        options[lower(trim(tokens[index].substr(0, separator)))] =
                            separator == tokens[index].npos ? ""
                                                            : trim(tokens[index].substr(separator + 1));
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
                            if (lower(options.at("type")) != "c3d4")
                            {
                                throw std::invalid_argument("Unsupported element: " +
                                                            options.at("type"));
                            }
                            part.m_elements.m_type = "C3D4";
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
                if (!in_part && keyword != "hyperelastic")
                {
                    continue;
                }
                const auto tokens = fields(line);
                if (keyword == "hyperelastic" && neo)
                {
                    materials[material] = {2 * std::stod(tokens.at(0)), 2 / std::stod(tokens.at(1))};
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
                    if (tokens.size() != 5)
                    {
                        throw std::invalid_argument("Expected four C3D4 nodes");
                    }
                    int id = integer(tokens[0]);
                    if (part.m_elements.m_tetrahedra.size() >= size_t(INT32_MAX) / 144)
                    {
                        throw std::length_error("Mesh exceeds sparse assembly index range");
                    }
                    if (!element_rows.emplace(id, part.m_elements.m_tetrahedra.size()).second)
                    {
                        throw std::invalid_argument("Duplicate element");
                    }
                    part.m_elements.m_tetrahedra.push_back({integer(tokens[1]), integer(tokens[2]),
                                                            integer(tokens[3]), integer(tokens[4])});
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
                    if (face.size() != 2 || face[0] != 's' || face[1] < '1' || face[1] > '4')
                    {
                        throw std::invalid_argument("Invalid C3D4 face " + face);
                    }
                    surfaces[surface].emplace_back(tokens[0], face[1] - '1');
                }
            }
            if (part.m_nodes.empty() || part.m_elements.m_tetrahedra.empty())
            {
                throw std::invalid_argument("Missing C3D4 mesh");
            }
            for (auto &tet : part.m_elements.m_tetrahedra)
            {
                for (auto &id : tet)
                {
                    id = node_rows.at(id);
                }
            }
            for (auto &[name, ids] : nsets)
            {
                auto &rows = part.m_node_sets[name];
                std::set<int> unique(ids.begin(), ids.end());
                for (auto id : unique)
                {
                    rows.push_back(node_rows.at(id));
                }
            }
            constexpr int faces[4][3] = {{0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {0, 3, 2}};
            for (auto &[name, entries] : surfaces)
            {
                for (auto &[target, side] : entries)
                {
                    auto add = [&](int p_id)
                    {
                        auto &tet = part.m_elements.m_tetrahedra.at(element_rows.at(p_id));
                        part.m_surfaces[name].push_back(
                            {tet[faces[side][0]], tet[faces[side][1]], tet[faces[side][2]]});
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
            auto &elements = part.m_elements;
            elements.m_mu.resize(elements.m_tetrahedra.size());
            elements.m_kappa.resize(elements.m_tetrahedra.size());
            for (auto &[region, name] : sections)
            {
                auto [mu, kappa] = materials.at(name);
                if (!(mu > 0 && kappa > 0 && std::isfinite(mu) && std::isfinite(kappa)))
                {
                    throw std::invalid_argument("Invalid Neo-Hookean constants for " + name);
                }
                for (auto label : elsets.at(region))
                {
                    auto index = element_rows.at(label);
                    elements.m_mu[index] = mu;
                    elements.m_kappa[index] = kappa;
                }
            }
            if (std::find(elements.m_mu.begin(), elements.m_mu.end(), 0.) != elements.m_mu.end())
            {
                throw std::invalid_argument("Missing solid section");
            }
        }
        catch (const std::exception &error)
        {
            throw std::runtime_error("INP line " + std::to_string(line_no) + " (" + keyword +
                                     "): " + error.what());
        }
        return part;
    }
} // namespace torchfea
