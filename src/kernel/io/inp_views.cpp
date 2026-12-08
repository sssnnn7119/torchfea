#include "io/inp_views.h"
#include <Eigen/Geometry>
#include <nlohmann/json.hpp>
#include <charconv>
#include <map>
#include <numbers>
#include <set>

namespace torchfea
{
    namespace
    {
        using Json = nlohmann::json;
        /// Parses a signed whole-number label, requiring the complete field to be numeric.
        int64_t label(std::string_view p_text)
        {
            int64_t value;
            const auto [end, error] = std::from_chars(p_text.data() + (p_text.starts_with('+') ? 1 : 0),
                                                      p_text.data() + p_text.size(), value);
            if (error != std::errc{} || end != p_text.data() + p_text.size())
                throw std::invalid_argument("Invalid INP set label: " + std::string(p_text));
            return value;
        }

        /// Expands the inclusive endpoints and signed stride of a generated set.
        void generate(const Json &p_members, std::set<int64_t> &p_out)
        {
            for (size_t i = 0; i < p_members.size(); i += 3)
            {
                auto current = label(p_members.at(i).get_ref<const std::string &>());
                const auto last = label(p_members.at(i + 1).get_ref<const std::string &>());
                const auto step = label(p_members.at(i + 2).get_ref<const std::string &>());
                if (step == 0)
                    throw std::invalid_argument("Zero increment in generated INP set");
                while (step > 0 ? current <= last : current >= last)
                {
                    p_out.insert(current);
                    if ((step > 0 && current > INT64_MAX - step) || (step < 0 && current < INT64_MIN - step))
                        break;
                    current += step;
                }
            }
        }
        /// Resolves each named set once and detects cycles in nested references.
        class SetResolver
        {
            std::map<std::string, std::vector<const Json *>> m_blocks;
            std::map<std::string, std::set<int64_t>> m_cache;
            std::set<std::string> m_active;
            bool m_numeric;

          public:
            /// Indexes the borrowed set blocks by name for the duration of this query.
            SetResolver(const Json &p_blocks, bool p_numeric) : m_numeric(p_numeric)
            {
                for (const auto &block : p_blocks)
                    this->m_blocks[block.at(0).get<std::string>()].push_back(&block);
            }
            /// Expands literal labels, generated ranges and named references in one set.
            const std::set<int64_t> &resolve(const std::string &p_name)
            {
                if (this->m_cache.contains(p_name))
                    return this->m_cache.at(p_name);
                if (!this->m_active.insert(p_name).second)
                    throw std::invalid_argument("Cyclic set reference: " + p_name);
                std::set<int64_t> labels;
                for (const auto *block : this->m_blocks[p_name])
                {
                    if (block->at(2) == true)
                        generate(block->at(1), labels);
                    else
                        for (const auto &member : block->at(1))
                        {
                            const auto &text = member.get_ref<const std::string &>();
                            if (this->m_numeric ||
                                (!text.empty() && text.find_first_not_of("0123456789") == text.npos))
                                labels.insert(label(text));
                            else
                            {
                                const auto &nested = this->resolve(text);
                                labels.insert(nested.begin(), nested.end());
                            }
                        }
                }
                this->m_active.erase(p_name);
                return this->m_cache.emplace(p_name, std::move(labels)).first->second;
            }
        };
    } // namespace

    std::map<std::string, std::vector<int>> inp_mesh_sets(const Json &p_blocks)
    {
        std::map<std::string, std::vector<int>> result;
        SetResolver resolver(p_blocks, false);
        for (const auto &b : p_blocks)
        {
            const auto &name = b.at(0).get_ref<const std::string &>();
            if (result.contains(name))
                continue;
            auto &ids = result[name];
            for (auto id : resolver.resolve(name))
            {
                if (id < 1 || id > INT32_MAX)
                    throw std::invalid_argument("Expected a positive 32-bit INP set label");
                ids.push_back(static_cast<int>(id));
            }
        }
        return result;
    }

    std::string inp_set_labels(std::string_view p_request)
    {
        const auto request = Json::parse(p_request);
        SetResolver resolver(request.at(1), request.at(2).get<bool>());
        return Json(resolver.resolve(request.at(0).get<std::string>())).dump();
    }

    std::string inp_views(std::string_view p_records)
    {
        const auto records = Json::parse(p_records);
        Json groups = Json::array();
        const auto group = [&](std::string p_kind, int64_t p_owner) {
            groups.push_back(Json::array({std::move(p_kind), p_owner, Json::object(), Json::object()}));
            return static_cast<int64_t>(groups.size() - 1);
        };
        const auto mesh = group("mesh", -1), assembly = group("assembly", -1);
        int64_t part = -1, material = -1, step = -1;
        bool in_assembly = false;
        static const std::map<std::string, std::string> step_fields{
            {"Boundary", "boundaries"},
            {"ConcentratedLoad", "concentrated_loads"},
            {"SurfaceLoad", "surface_loads"},
            {"DistributedLoad", "distributed_loads"},
            {"Output", "outputs"},
            {"NodeOutput", "node_outputs"},
            {"ElementOutput", "element_outputs"}};
        static const std::map<std::string, std::string> mesh_fields{
            {"Nodes", "node_blocks"}, {"Elements", "elements"}, {"ElementSet", "element_sets"},
            {"NodeSet", "node_sets"}, {"Surface", "surfaces"},  {"SolidSection", "sections"}};
        for (size_t i = 0; i < records.size(); ++i)
        {
            const auto &r = records.at(i);
            const auto type = r.at(0).get<std::string>(), word = r.at(1).get<std::string>();
            if (type == "PartDefinition")
            {
                part = group("part", i);
                material = -1;
            }
            else if (word == "END PART")
                part = -1;
            else if (type == "AssemblyDefinition")
            {
                groups[assembly][1] = i;
                in_assembly = true;
                material = -1;
            }
            else if (word == "END ASSEMBLY")
                in_assembly = false;
            else if (type == "MaterialDefinition")
                material = group("material", i);
            else if (type == "StepDefinition")
            {
                step = group("step", i);
                material = -1;
            }
            else if (word == "END STEP")
                step = -1;
            else if (material >= 0 && (type == "Elastic" || type == "Hyperelastic" || type == "Density"))
                groups[material][2][type == "Elastic"        ? "elastic"
                                    : type == "Hyperelastic" ? "hyperelastic"
                                                             : "density"] = i;
            else if (type == "Instance")
                groups[assembly][3]["instances"].push_back(i);
            else if (step >= 0)
            {
                if (type == "Static")
                    groups[step][2]["static"] = i;
                else
                {
                    const auto f = step_fields.find(type);
                    groups[step][3][f == step_fields.end() ? "other_records" : f->second].push_back(i);
                }
            }
            else if (const auto f = mesh_fields.find(type); f != mesh_fields.end())
            {
                const auto target = part >= 0 ? part : mesh;
                groups[target][3][f->second].push_back(i);
                if (in_assembly && type != "Elements" && type != "SolidSection")
                    groups[assembly][3][f->second].push_back(i);
                if (r.at(2) == true && (type == "Nodes" || type == "Elements"))
                    groups[target][3][type == "Nodes" ? "inline_nodes" : "inline_elements"].push_back(i);
            }
        }
        return groups.dump();
    }

    void inp_placement(const double *p_translation, const double *p_rotation, double *p_matrix)
    {
        Eigen::Map<Eigen::Matrix<double, 4, 4, Eigen::RowMajor>> matrix(p_matrix);
        matrix.setIdentity();
        if (p_translation)
            matrix.topRightCorner<3, 1>() = Eigen::Map<const Eigen::Vector3d>(p_translation);
        if (!p_rotation)
            return;
        const Eigen::Map<const Eigen::Vector3d> origin(p_rotation);
        const Eigen::Vector3d axis = Eigen::Map<const Eigen::Vector3d>(p_rotation + 3) - origin;
        if (axis.squaredNorm() == 0)
            throw std::invalid_argument("Coincident INP rotation axis endpoints");
        const auto rotation =
            Eigen::AngleAxisd(p_rotation[6] * std::numbers::pi / 180., axis.normalized()).toRotationMatrix();
        matrix.topLeftCorner<3, 3>() = rotation;
        matrix.topRightCorner<3, 1>() = (rotation * (matrix.topRightCorner<3, 1>() - origin) + origin).eval();
    }
} // namespace torchfea
