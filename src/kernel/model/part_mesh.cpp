#include "model/part.h"

#include "detail/registered_names.h"
#include "model/elements/elements.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <set>
#include <stdexcept>
#include <tuple>

namespace torchfea
{
    namespace
    {
        // Python formats coordinates after Tensor.tolist() promotes them to Python scalars.
        std::string coordinate_text(const torch::Tensor &p_coordinate)
        {
            if (!p_coordinate.is_floating_point())
            {
                return std::to_string(p_coordinate.item<int64_t>());
            }
            const double value = p_coordinate.item<double>();
            char buffer[64];
            auto end =
                std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::scientific).ptr;
            const std::string scientific(buffer, end);
            if (!std::isfinite(value))
            {
                return scientific;
            }
            const int exponent = std::stoi(scientific.substr(scientific.find('e') + 1));
            if (exponent < -4 || exponent >= 16)
            {
                return scientific;
            }
            end = std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::fixed).ptr;
            const std::string fixed(buffer, end);
            return fixed.find('.') == std::string::npos ? fixed + ".0" : fixed;
        }

        void write_set(std::ostream &p_file, const std::string &p_header, const torch::Tensor &p_indices)
        {
            const auto sorted = std::get<0>(p_indices.to(torch::kCPU, torch::kLong).reshape({-1}).sort());
            if (sorted.numel() == 0)
            {
                return;
            }
            p_file << p_header << '\n';
            const auto rows = sorted.accessor<int64_t, 1>();
            for (int64_t i = 0; i < sorted.numel(); ++i)
            {
                p_file << rows[i] + 1 << ((i % 10 == 9 || i + 1 == sorted.numel()) ? "\n" : ", ");
            }
        }
    } // namespace

    void Part::merge_elements(const std::vector<std::string> &p_element_name_list,
                              const std::string &p_element_name_new)
    {
        if (p_element_name_list.size() < 2)
        {
            const auto elems0 = this->m_elems.at(p_element_name_list.at(0));
            this->add_element(elems0, p_element_name_new);
            this->delete_element(p_element_name_list[0]);
            return;
        }
        for (const auto &name : p_element_name_list)
        {
            if (!this->m_elems.contains(name))
            {
                throw std::invalid_argument("Element '" + name + "' not found in the model");
            }
        }
        const auto element_type = element_class_name(*this->m_elems.at(p_element_name_list[0]));
        for (size_t i = 1; i < p_element_name_list.size(); ++i)
        {
            const auto &name = p_element_name_list[i];
            if (element_class_name(*this->m_elems.at(name)) != element_type)
            {
                throw std::invalid_argument("Cannot merge elements of different types.");
            }
        }
        std::vector<torch::Tensor> merged_elems;
        std::vector<torch::Tensor> merged_index;
        for (const auto &name : p_element_name_list)
        {
            merged_elems.push_back(this->m_elems.at(name)->m_elems);
            merged_index.push_back(this->m_elems.at(name)->m_elems_index);
        }
        const auto connectivity = torch::cat(merged_elems, 0);
        const auto indices = torch::cat(merged_index, 0);
        const auto merged_element = initialize_element(element_type, indices, connectivity);
        this->add_element(merged_element, p_element_name_new);
        for (const auto &name : p_element_name_list)
        {
            this->delete_element(name);
        }
    }

    std::span<const std::array<int64_t, 2>> Part::_get_linear_edges_for_element_type(
        const std::string &p_element_type)
    {
        static constexpr std::array<std::array<int64_t, 2>, 6> tetrahedron{
            {{0, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3}, {2, 3}}};
        static constexpr std::array<std::array<int64_t, 2>, 9> wedge{
            {{0, 1}, {1, 2}, {0, 2}, {3, 4}, {4, 5}, {3, 5}, {0, 3}, {1, 4}, {2, 5}}};
        static constexpr std::array<std::array<int64_t, 2>, 12> brick{
            {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6}, {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}}};
        if (p_element_type == "C3D4")
        {
            return tetrahedron;
        }
        if (p_element_type == "C3D6")
        {
            return wedge;
        }
        if (p_element_type == "C3D8" || p_element_type == "C3D8R")
        {
            return brick;
        }
        throw std::invalid_argument("Unsupported element type '" + p_element_type + "' for edge extraction.");
    }

    torch::Tensor Part::_build_quadratic_connectivity(
        const std::string &p_element_type, const torch::Tensor &p_elems,
        const std::map<std::pair<int64_t, int64_t>, int64_t> &p_edge_to_mid_index)
    {
        const auto mid = [&](const int64_t p_i, const int64_t p_j) {
            const auto edge0 = p_elems.select(1, p_i).to(torch::kCPU, torch::kLong);
            const auto edge1 = p_elems.select(1, p_j).to(torch::kCPU, torch::kLong);
            const auto n1 = edge0.accessor<int64_t, 1>();
            const auto n2 = edge1.accessor<int64_t, 1>();
            std::vector<int64_t> mid_idx;
            mid_idx.reserve(edge0.numel());
            for (int64_t row = 0; row < edge0.numel(); ++row)
            {
                mid_idx.push_back(p_edge_to_mid_index.at({n1[row], n2[row]}));
            }
            return torch::tensor(mid_idx,
                                 torch::TensorOptions().dtype(torch::kLong).device(p_elems.device()));
        };
        auto columns = p_elems.unbind(1);
        for (const auto &[i, j] : _get_linear_edges_for_element_type(p_element_type))
        {
            columns.push_back(mid(i, j));
        }
        return torch::stack(columns, 1);
    }

    void Part::convert_linear_to_quadratic_elements(const std::vector<std::string> &p_element_name_list,
                                                    const std::vector<std::string> &p_new_element_name_list,
                                                    const bool p_if_update_setnodes)
    {
        if (p_element_name_list.size() != p_new_element_name_list.size())
        {
            throw std::invalid_argument(
                "element_name_list and new_element_name_list must have the same length.");
        }
        if (std::set(p_new_element_name_list.begin(), p_new_element_name_list.end()).size() !=
            p_new_element_name_list.size())
        {
            throw std::invalid_argument("new_element_name_list contains duplicate names.");
        }
        static const std::map<std::string, std::string> supported_conversion{
            {"C3D4", "C3D10"}, {"C3D6", "C3D15"}, {"C3D8", "C3D20"}, {"C3D8R", "C3D20"}};
        std::vector<std::tuple<std::string, std::string, std::shared_ptr<BaseElement>>> selected;
        const auto reserved_new_names = this->get_element_names();
        for (size_t i = 0; i < p_element_name_list.size(); ++i)
        {
            const auto &old_name = p_element_name_list[i];
            const auto &new_name = p_new_element_name_list[i];
            if (!this->m_elems.contains(old_name))
            {
                throw std::invalid_argument("Element '" + old_name + "' not found in the model.");
            }
            if (std::find(reserved_new_names.begin(), reserved_new_names.end(), new_name) !=
                    reserved_new_names.end() &&
                new_name != old_name)
            {
                throw std::invalid_argument("New element name '" + new_name +
                                            "' already exists in the model.");
            }
            const auto &element = this->m_elems.at(old_name);
            const auto old_type = element_class_name(*element);
            if (!supported_conversion.contains(old_type))
            {
                throw std::invalid_argument("Unsupported linear element type '" + old_type + "'.");
            }
            selected.emplace_back(old_name, new_name, element);
        }
        std::map<std::pair<int64_t, int64_t>, int64_t> edge_to_mid_index;
        const auto node_count = this->m_nodes.size(0);
        std::vector<torch::Tensor> edges_all;
        for (const auto &[old_name, new_name, element] : selected)
        {
            const auto linear_edges_idx = _get_linear_edges_for_element_type(element_class_name(*element));
            const auto &elems = element->m_elems;
            std::vector<int64_t> indices;
            for (const auto &[i, j] : linear_edges_idx)
            {
                indices.push_back(i);
                indices.push_back(j);
            }
            const auto linear_edges =
                elems.index_select(1, torch::tensor(indices, torch::kLong).to(elems.device())).cpu();
            edges_all.push_back(linear_edges.reshape({-1, 2}));
        }
        const auto sorted_edges = std::get<0>(torch::cat(edges_all, 0).sort(1)).to(torch::kLong);
        const auto large_number = sorted_edges.max() + 1;
        const auto edge_hash = sorted_edges.select(1, 0) * large_number + sorted_edges.select(1, 1);
        const auto hashes = edge_hash.accessor<int64_t, 1>();
        std::map<int64_t, int64_t> first_indices;
        for (int64_t i = 0; i < edge_hash.numel(); ++i)
        {
            first_indices.try_emplace(hashes[i], i);
        }
        std::vector<int64_t> unique_indices;
        for (const auto &[key, index] : first_indices)
        {
            unique_indices.push_back(index);
        }
        const auto unique_edges = sorted_edges.index_select(0, torch::tensor(unique_indices, torch::kLong));
        const auto edges = unique_edges.accessor<int64_t, 2>();
        std::vector<std::pair<int64_t, int64_t>> edge_order;
        for (int64_t i = 0; i < unique_edges.size(0); ++i)
        {
            const int64_t n1 = edges[i][0];
            const int64_t n2 = edges[i][1];
            edge_to_mid_index[{n1, n2}] = node_count + i;
            edge_order.emplace_back(n1, n2);
            edge_to_mid_index[{n2, n1}] = node_count + i;
            if (n1 != n2)
            {
                edge_order.emplace_back(n2, n1);
            }
        }
        const auto new_node_tensor = this->m_nodes.index({unique_edges}).mean(1);
        this->m_nodes = torch::cat({this->m_nodes, new_node_tensor}, 0);
        for (const auto &[old_name, new_name, element] : selected)
        {
            const auto old_type = element_class_name(*element);
            const auto &new_type = supported_conversion.at(old_type);
            const auto new_connectivity =
                _build_quadratic_connectivity(old_type, element->m_elems, edge_to_mid_index);
            const auto new_element = initialize_element(new_type, element->m_elems_index, new_connectivity);
            new_element->set_density(element->get_density());
            new_element->m_materials = element->m_materials;
            new_element->m_material_order = element->m_material_order;
            for (const auto &[name, indices] : element->m_material_element_indices)
            {
                new_element->m_material_element_indices[name] = indices.to(torch::kCPU, torch::kLong).clone();
            }
            this->delete_element(old_name);
            this->add_element(new_element, new_name);
        }
        this->m_mid_pt_idxmap = edge_to_mid_index;
        std::vector<int64_t> rows;
        for (const auto &[n1, n2] : edge_order)
        {
            rows.insert(rows.end(), {n1, n2, edge_to_mid_index.at({n1, n2})});
        }
        this->m_mid_pt_idxmap_torch = torch::tensor(rows, torch::kLong).reshape({-1, 3});
        if (p_if_update_setnodes)
        {
            for (auto &[key, set_nodes] : this->m_set_nodes)
            {
                const auto values = set_nodes.to(torch::kCPU, torch::kLong).contiguous();
                const auto labels = values.accessor<int64_t, 1>();
                std::set<int64_t> new_set_nodes;
                for (int64_t i = 0; i < values.size(0); ++i)
                {
                    new_set_nodes.insert(labels[i]);
                }
                for (int64_t i = 0; i < unique_edges.size(0); ++i)
                {
                    const int64_t n1 = edges[i][0];
                    const int64_t n2 = edges[i][1];
                    if (new_set_nodes.contains(n1) && new_set_nodes.contains(n2))
                    {
                        const auto mid_idx = edge_to_mid_index.at({n1, n2});
                        new_set_nodes.insert(mid_idx);
                    }
                }
                set_nodes = torch::tensor(std::vector<int64_t>(new_set_nodes.begin(), new_set_nodes.end()),
                                          torch::kLong);
            }
        }
    }

    void Part::export_inp(const std::filesystem::path &p_file_path, const std::string &p_part_name) const
    {
        std::ofstream f;
        f.exceptions(std::ios::failbit | std::ios::badbit);
        f.open(p_file_path, std::ios::binary);
        f << "** Generated by torchfea Part.export_inp\n";
        f << "*Part, name=" << p_part_name << "\n*Node\n";
        const auto nodes = this->m_nodes.cpu();
        for (int64_t node_id = 1; node_id <= nodes.size(0); ++node_id)
        {
            const auto coords = nodes[node_id - 1];
            f << node_id << ", " << coordinate_text(coords[0]) << ", " << coordinate_text(coords[1]) << ", "
              << coordinate_text(coords[2]) << '\n';
        }
        std::map<std::string, std::vector<std::shared_ptr<BaseElement>>> elements_by_type;
        std::vector<std::string> type_order;
        for (const auto &name : this->get_element_names())
        {
            const auto &element = this->m_elems.at(name);
            const auto elem_type = element_class_name(*element);
            if (!elements_by_type.contains(elem_type))
            {
                type_order.push_back(elem_type);
            }
            elements_by_type[elem_type].push_back(element);
        }
        for (const auto &elem_type : type_order)
        {
            f << "*Element, type=" << elem_type << '\n';
            for (const auto &element : elements_by_type.at(elem_type))
            {
                const auto connectivity = element->m_elems.to(torch::kCPU, torch::kLong);
                const auto element_ids = element->m_elems_index.to(torch::kCPU, torch::kLong);
                const auto elem_rows = connectivity.accessor<int64_t, 2>();
                const auto ids = element_ids.reshape({-1});
                const auto labels = ids.accessor<int64_t, 1>();
                for (int64_t i = 0; i < std::min(connectivity.size(0), ids.numel()); ++i)
                {
                    f << labels[i] + 1;
                    for (int64_t j = 0; j < connectivity.size(1); ++j)
                    {
                        f << ", " << elem_rows[i][j] + 1;
                    }
                    f << '\n';
                }
            }
        }
        for (const auto &set_name : detail::registered_names(this->m_set_nodes, this->m_node_set_order))
        {
            write_set(f, "*Nset, nset=" + set_name, this->m_set_nodes.at(set_name));
        }
        for (const auto &set_name : detail::registered_names(this->m_set_elements, this->m_element_set_order))
        {
            write_set(f, "*Elset, elset=" + set_name, this->m_set_elements.at(set_name));
        }
        for (const auto &surface_name : this->m_surfaces.keys())
        {
            const auto &surface_items = this->m_surfaces[surface_name];
            if (surface_items.empty())
            {
                continue;
            }
            f << "*Surface, type=ELEMENT, name=" << surface_name << '\n';
            for (const auto &[elem_ids, surface_index] : surface_items)
            {
                const auto elem_ids_iter = elem_ids.to(torch::kCPU, torch::kLong).ravel();
                const auto ids = elem_ids_iter.accessor<int64_t, 1>();
                for (int64_t i = 0; i < elem_ids_iter.numel(); ++i)
                {
                    f << ids[i] + 1 << ", S" << surface_index + 1 << '\n';
                }
            }
        }
        f << "*End Part\n";
        f.close();
    }
} // namespace torchfea
