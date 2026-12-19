#include "cad/history.h"
#include "cad/gmsh.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <numbers>
#include <random>
#include <set>

namespace torchfea::cad
{
    namespace
    {
        std::string read_file(const std::filesystem::path &p_path)
        {
            std::ifstream stream(p_path, std::ios::binary);
            if (!stream)
                throw std::ios_base::failure("Cannot open CAD file: " + p_path.string());
            return {std::istreambuf_iterator<char>(stream), {}};
        }

        void write_file(const std::filesystem::path &p_path, const std::string &p_data)
        {
            std::ofstream stream;
            stream.exceptions(std::ios::badbit | std::ios::failbit);
            stream.open(p_path, std::ios::binary);
            stream << p_data;
            stream.close();
        }

        // STEP replay uses embedded bytes, never a path supplied by a history document.
        struct StepFile
        {
            std::filesystem::path m_dir;
            StepFile()
            {
                std::random_device random;
                do
                {
                    this->m_dir =
                        std::filesystem::temp_directory_path() / ("torchfea-step-" + std::to_string(random()));
                } while (!std::filesystem::create_directory(this->m_dir));
            }
            ~StepFile()
            {
                std::error_code error;
                std::filesystem::remove(this->path(), error);
                std::filesystem::remove(this->m_dir, error);
            }
            std::filesystem::path path() const { return this->m_dir / "model.step"; }
        };

        std::vector<int> volumes(const GmshArray<int> &p_entities)
        {
            std::vector<int> result;
            for (size_t i = 0; i + 1 < p_entities.m_size; i += 2)
                if (p_entities.m_data[i] == 3)
                    result.insert(result.end(), {3, p_entities.m_data[i + 1]});
            return result;
        }

        template <class T>
        void select(std::map<std::string, T> &p_sets, const std::string &p_key, const std::string &p_name)
        {
            const auto source = p_sets.find(p_key);
            if (source == p_sets.end() || p_name == "part_extern" || !p_sets.emplace(p_name, source->second).second)
                throw std::invalid_argument("Invalid or duplicate CAD selection: " + p_name + " (" + p_key + ")");
        }
    }

    std::string CADHistory::add_operation(CADOperation p_operation, std::string p_name)
    {
        p_operation.validate();
        std::set<std::string> names, active;
        for (const auto &op : this->m_operations)
        {
            names.insert(op.m_id);
            active.insert(op.m_id);
            for (const auto &input : op.m_inputs)
                active.erase(input);
        }
        for (const auto &input : p_operation.m_inputs)
            if (!active.erase(input))
                throw std::invalid_argument("Unknown or consumed CAD input: " + input);
        if (p_name.empty())
        {
            for (size_t i = 1;; ++i)
            {
                p_name = p_operation.m_type + "-" + std::to_string(i);
                if (!names.contains(p_name))
                    break;
            }
        }
        if (names.contains(p_name))
            throw std::invalid_argument("Duplicate CAD operation: " + p_name);
        p_operation.m_id = p_name;
        this->m_operations.push_back(std::move(p_operation));
        return p_name;
    }

    std::string CADHistory::import_step(const std::filesystem::path &p_path, std::string p_name)
    {
        return this->add_operation({"StepImport", {}, {}, read_file(p_path), {}}, std::move(p_name));
    }

    std::string CADHistory::_add_set(std::string p_kind, std::string p_selector, std::string p_name)
    {
        if (p_selector == "all")
            p_selector = "cad:all";
        const auto exists = [&](const std::string &p_candidate)
        {
            return std::ranges::any_of(this->m_sets, [&](const auto &p_set)
                                       { return p_set.m_kind == p_kind && p_set.m_name == p_candidate; });
        };
        if (p_name.empty())
        {
            std::string prefix = p_kind + "Set_";
            prefix[0] = static_cast<char>(std::toupper(prefix[0]));
            size_t i = 0;
            do
            {
                p_name = prefix + std::to_string(i++);
            } while (exists(p_name));
        }
        if (exists(p_name))
            throw std::invalid_argument("Duplicate CAD selection: " + p_name);
        this->m_sets.push_back({std::move(p_kind), std::move(p_selector), p_name});
        return p_name;
    }

    std::string CADHistory::add_node_set(std::string p_selector, std::string p_name)
    {
        return this->_add_set("node", std::move(p_selector), std::move(p_name));
    }

    std::string CADHistory::add_surface_set(std::string p_selector, std::string p_name)
    {
        return this->_add_set("surface", std::move(p_selector), std::move(p_name));
    }

    std::string CADHistory::add_element_set(std::string p_selector, std::string p_name)
    {
        return this->_add_set("element", std::move(p_selector), std::move(p_name));
    }

    void CADHistory::_replay() const
    {
        constexpr double pi = std::numbers::pi;
        if (this->m_operations.empty())
            throw std::invalid_argument("Empty CAD history.");
        std::map<std::string, std::vector<int>> active;
        for (const auto &op : this->m_operations)
        {
            const auto &type = op.m_type;
            const auto &v = op.m_values;
            std::vector<int> result;
            if (type == "Box")
                result = {3, TORCHFEA_GMSH(ModelOccAddBox, v[0], v[1], v[2], v[3], v[4], v[5], -1)};
            else if (type == "Wedge")
                result = {3, TORCHFEA_GMSH(ModelOccAddWedge, v[0], v[1], v[2], v[3], v[4], v[5], -1, v[6], nullptr, 0)};
            else if (type == "Cylinder")
                result = {3, TORCHFEA_GMSH(ModelOccAddCylinder, v[0], v[1], v[2], v[3], v[4], v[5], v[6], -1, 2 * pi)};
            else if (type == "Sphere")
                result = {3, TORCHFEA_GMSH(ModelOccAddSphere, v[0], v[1], v[2], v[3], -1, -pi / 2, pi / 2, 2 * pi)};
            else if (type == "Cone")
                result = {3,
                          TORCHFEA_GMSH(ModelOccAddCone, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], -1, 2 * pi)};
            else if (type == "Torus")
                result = {3, TORCHFEA_GMSH(ModelOccAddTorus, v[0], v[1], v[2], v[3], v[4], -1, 2 * pi, nullptr, 0)};
            else if (type == "StepImport")
            {
                const StepFile file;
                write_file(file.path(), op.m_step);
                GmshArray<int> imported;
                TORCHFEA_GMSH(ModelOccImportShapes, file.path().string().c_str(), &imported.m_data, &imported.m_size, 1,
                              "step");
                result = volumes(imported);
            }
            else if (op.m_inputs.size() == 2)
            {
                const auto &a = active.at(op.m_inputs[0]);
                const auto &b = active.at(op.m_inputs[1]);
                GmshArray<int> out;
                GmshArray<int *> mapping;
                GmshArray<size_t> lengths;
                const auto boolean = type == "Fuse"        ? TORCHFEA_GMSH_SYMBOL(ModelOccFuse)
                                     : type == "Cut"       ? TORCHFEA_GMSH_SYMBOL(ModelOccCut)
                                     : type == "Intersect" ? TORCHFEA_GMSH_SYMBOL(ModelOccIntersect)
                                                           : TORCHFEA_GMSH_SYMBOL(ModelOccFragment);
                GmshSession::call(type.c_str(), boolean, a.data(), a.size(), b.data(), b.size(), &out.m_data,
                                  &out.m_size, &mapping.m_data, &lengths.m_data, &mapping.m_size, -1, 1, 1);
                result = volumes(out);
            }
            else
            {
                result = std::move(active.at(op.m_inputs[0]));
                if (type == "Translate")
                    TORCHFEA_GMSH(ModelOccTranslate, result.data(), result.size(), v[0], v[1], v[2]);
                if (type == "Rotate")
                    TORCHFEA_GMSH(ModelOccRotate, result.data(), result.size(), v[0], v[1], v[2], v[3], v[4], v[5],
                                  v[6]);
                if (type == "Dilate")
                    TORCHFEA_GMSH(ModelOccDilate, result.data(), result.size(), v[0], v[1], v[2], v[3], v[4], v[5]);
                if (type == "Mirror")
                    TORCHFEA_GMSH(ModelOccMirror, result.data(), result.size(), v[0], v[1], v[2], v[3]);
            }
            if (result.empty())
                throw std::runtime_error("CAD operation produced no solid: " + op.m_id);
            for (const auto &input : op.m_inputs)
                active.erase(input);
            active.emplace(op.m_id, std::move(result));
        }
        TORCHFEA_GMSH(ModelOccSynchronize);
    }

    TriangleMesh CADHistory::preview() const
    {
        const GmshSession session;
        this->_replay();
        return generate_preview(this->m_mesh_size);
    }

    MeshData CADHistory::mesh_data() const
    {
        const GmshSession session;
        this->_replay();
        auto result = generate_volume(this->m_mesh_size, this->m_exterior_surface);
        for (const auto &[kind, selector, name] : this->m_sets)
        {
            const bool all = selector == "cad:all";
            const auto pos = selector.rfind(':');
            const auto tag = selector.substr(pos + 1);
            const auto prefix = selector.substr(0, pos);
            if (!all && (tag.empty() || tag.find_first_not_of("0123456789") != std::string::npos))
                throw std::invalid_argument("Invalid CAD selector: " + selector);
            if (kind == "surface" && (all || prefix == "cad:surface"))
            {
                select(result.m_surfaces, all ? this->m_exterior_surface : "gmsh_surface_" + tag, name);
                select(result.m_node_sets, all ? "surface_all" : "gmsh_nodes_" + tag, "surface_" + name + "_nodes");
            }
            else if (kind == "element" && (all || prefix == "cad:volume"))
                select(result.m_element_sets, all ? "all" : "gmsh_volume_" + tag, name);
            else if (kind == "node" &&
                     (all || prefix == "cad:surface" || prefix == "cad:curve" || prefix == "cad:vertex"))
                select(result.m_node_sets,
                       all ? "all" : "gmsh_" + (prefix == "cad:surface" ? "nodes" : prefix.substr(4)) + "_" + tag,
                       name);
            else
                throw std::invalid_argument("Invalid CAD " + kind + " selector: " + selector);
        }
        return result;
    }

    void CADHistory::export_step(const std::filesystem::path &p_path) const
    {
        const GmshSession session;
        this->_replay();
        const StepFile file;
        TORCHFEA_GMSH(Write, file.path().string().c_str());
        std::filesystem::copy_file(file.path(), p_path, std::filesystem::copy_options::overwrite_existing);
    }

    std::string CADHistory::to_json() const
    {
        nlohmann::json doc = {{"version", 1},
                              {"mesh_size", this->m_mesh_size},
                              {"exterior_surface", this->m_exterior_surface},
                              {"operations", nlohmann::json::array()},
                              {"sets", nlohmann::json::array()}};
        for (const auto &op : this->m_operations)
            doc["operations"].push_back({{"type", op.m_type},
                                         {"id", op.m_id},
                                         {"values", op.m_values},
                                         {"inputs", op.m_inputs},
                                         {"step", op.m_step}});
        for (const auto &s : this->m_sets)
            doc["sets"].push_back({{"kind", s.m_kind}, {"name", s.m_name}, {"selector", s.m_selector}});
        return doc.dump(2);
    }

    CADHistory CADHistory::from_json(const std::string &p_document)
    {
        const auto doc = nlohmann::json::parse(p_document);
        if (doc.at("version") != 1 || !doc.at("operations").is_array() || !doc.at("sets").is_array())
            throw std::invalid_argument("Invalid or unsupported CAD history document.");
        CADHistory history(doc.at("mesh_size").get<double>());
        history.m_exterior_surface = doc.at("exterior_surface");
        for (const auto &op : doc.at("operations"))
            history.add_operation({op.at("type"), op.at("values"), op.at("inputs"), op.at("step"), {}}, op.at("id"));
        for (const auto &s : doc.at("sets"))
        {
            const auto kind = s.at("kind").get<std::string>();
            if (kind != "surface" && kind != "node" && kind != "element")
                throw std::invalid_argument("Invalid CAD set kind.");
            history._add_set(kind, s.at("selector"), s.at("name"));
        }
        return history;
    }

    void CADHistory::save(const std::filesystem::path &p_path) const
    {
        write_file(p_path, this->to_json());
    }

    CADHistory CADHistory::load(const std::filesystem::path &p_path)
    {
        return from_json(read_file(p_path));
    }
}
