#include "converters/inp.h"

#include "detail/registered_names.h"
#include "model/boundarys/boundary_condition.h"
#include "model/boundarys/boundary_condition_rp.h"
#include "model/constraints/couple.h"
#include "model/elements/elements.h"
#include "model/elements/materials/linear_elastic.h"
#include "model/elements/materials/mooney_rivlin.h"
#include "model/elements/materials/neo_hookean.h"
#include "model/elements/materials/ogden.h"
#include "model/elements/materials/yeoh.h"
#include "model/loads/body_force.h"
#include "model/loads/concentrate_force.h"
#include "model/loads/contact.h"
#include "model/loads/contact_self.h"
#include "model/loads/moment.h"
#include "model/loads/penalty_dof.h"
#include "model/loads/pressure.h"
#include "model/loads/single_dof_joint.h"
#include "model/loads/spherical_joint.h"
#include "model/loads/spring_rp_point.h"
#include "model/loads/spring_rp_rp.h"
#include "solver/static/solver.h"
#include "utils/rotation.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <set>
#include <sstream>

namespace torchfea
{
    namespace
    {
        torch::Tensor _array(const torch::Tensor &p_value)
        {
            const auto result = p_value.detach().cpu();
            if (!result.isfinite().all().item<bool>())
            {
                throw std::invalid_argument("Abaqus export requires finite numeric values.");
            }
            return result;
        }
        double _scalar(const torch::Tensor &p_value, const std::string &p_description)
        {
            const auto array = _array(p_value);
            if (array.numel() != 1)
            {
                throw std::invalid_argument(p_description + ": a uniform scalar is required.");
            }
            return array.item<double>();
        }
        template <class T> std::vector<T> entries(const torch::Tensor &p_tensor)
        {
            const auto values = p_tensor.to(torch::kCPU, c10::CppTypeToScalarType<T>::value).contiguous();
            if (!values.numel())
            {
                return {};
            }
            const auto *data = static_cast<const T *>(values.const_data_ptr());
            return {data, data + values.numel()};
        }
        std::array<double, 3> axis_values(const torch::Tensor &p_axis)
        {
            const auto data = entries<double>(p_axis);
            return {data.at(0), data.at(1), data.at(2)};
        }
        std::string ascii_comment(const std::string &p_text)
        {
            std::ostringstream out;
            for (size_t i = 0; i < p_text.size();)
            {
                const auto first = static_cast<unsigned char>(p_text[i++]);
                if (first < 128)
                {
                    out << ((first == '\n' || first == '\r') ? ' ' : static_cast<char>(first));
                    continue;
                }
                const int count = (first & 0xe0) == 0xc0   ? 1
                                  : (first & 0xf0) == 0xe0 ? 2
                                  : (first & 0xf8) == 0xf0 ? 3
                                                           : 0;
                uint32_t value = first & (0x7f >> (count + 1));
                if (!count || count > static_cast<int>(p_text.size() - i))
                {
                    throw std::invalid_argument("Invalid UTF-8 in model object name.");
                }
                for (int j = 0; j < count; ++j)
                {
                    const auto next = static_cast<unsigned char>(p_text[i++]);
                    if ((next & 0xc0) != 0x80)
                    {
                        throw std::invalid_argument("Invalid UTF-8 in model object name.");
                    }
                    value = (value << 6) | (next & 0x3f);
                }
                out << (value < 256      ? "\\x"
                        : value <= 65535 ? "\\u"
                                         : "\\U")
                    << std::hex
                    << std::setw(value < 256      ? 2
                                 : value <= 65535 ? 4
                                                  : 8)
                    << std::setfill('0') << value;
            }
            return out.str();
        }
    } // namespace

    // Python _ControllerToInp. A leading underscore followed by a capital is reserved in C++.
    class ControllerToInp
    {
      public:
        ControllerToInp(const FEAController &p_controller, const bool p_nlgeom,
                        const bool p_native_interactions)
            : m_assembly(*p_controller.m_assembly), m_nlgeom(p_nlgeom),
              m_native_interactions(p_native_interactions)
        {
        }
        void write(const std::vector<std::string> &p_lines)
        {
            for (const auto &line : p_lines)
            {
                this->m_model.append_line(line + "\n");
            }
        }
        std::string name(const std::string &p_prefix)
        {
            ++this->m_name_count;
            return "TF_" + p_prefix + "_" + std::to_string(this->m_name_count);
        }
        void comment(const std::string &p_text)
        {
            auto text = ascii_comment(p_text);
            while (text.size() > 240)
            {
                auto split = text.rfind(' ', 240);
                if (split == text.npos || !split)
                {
                    split = 240;
                }
                this->write({"** " + text.substr(0, split)});
                text.erase(0, split);
                text.erase(0, text.find_first_not_of(' '));
            }
            if (!text.empty())
            {
                this->write({"** " + text});
            }
        }
        std::string set(const std::string &p_kind, const torch::Tensor &p_ids,
                        std::optional<std::string> p_name = {})
        {
            const auto ids = entries<int64_t>(p_ids);
            const std::set<int64_t> sorted(ids.begin(), ids.end());
            if (sorted.empty())
            {
                throw std::invalid_argument("Cannot export an empty " + p_kind + ".");
            }
            if (!p_name)
            {
                p_name = this->name(p_kind);
            }
            std::vector<std::string> members;
            for (const auto id : sorted)
            {
                members.push_back(std::to_string(id));
            }
            if (p_kind == "Nset")
            {
                this->m_model.m_records.push_back(std::make_shared<inp::NodeSet>(*p_name, members));
            }
            else if (p_kind == "Elset")
            {
                this->m_model.m_records.push_back(std::make_shared<inp::ElementSet>(*p_name, members));
            }
            else
            {
                throw std::invalid_argument("Unsupported set type '" + p_kind + "'.");
            }
            return *p_name;
        }
        int64_t add_node(const torch::Tensor &p_point)
        {
            const auto point = _array(p_point).reshape({-1});
            if (point.numel() != 3)
            {
                throw std::invalid_argument("Node coordinates must have three components.");
            }
            const auto label = this->m_next_node++;
            this->m_model.m_records.push_back(
                std::make_shared<inp::Nodes>(torch::tensor({label}, torch::kLong), point.reshape({1, 3})));
            return label;
        }
        const Part &part(const std::string &p_instance_name) const
        {
            const auto &instance = this->m_assembly.m_instances.at(p_instance_name);
            if (instance->m_enabled == false)
            {
                throw std::invalid_argument("Object references disabled instance '" + p_instance_name + "'.");
            }
            return *this->m_assembly.m_parts.at(instance->m_part_name);
        }
        torch::Tensor nodes_in_set(const std::string &p_instance_name, const std::string &p_set_name) const
        {
            const auto &part = this->part(p_instance_name);
            auto indices = _array(part.m_set_nodes.at(p_set_name));
            if (!indices.numel())
            {
                throw std::invalid_argument("Empty node set '" + p_instance_name + "." + p_set_name + "'.");
            }
            indices = indices.to(torch::kLong).reshape({-1});
            const auto &nodes = this->m_node_ids.at(p_instance_name);
            if ((indices < 0).any().item<bool>() || (indices >= nodes.numel()).any().item<bool>())
            {
                throw std::invalid_argument("Invalid node set '" + p_instance_name + "." + p_set_name + "'.");
            }
            return nodes.index({indices});
        }
        static torch::Tensor _field(const torch::Tensor &p_value, const BaseElement &p_block,
                                    const std::string &p_description)
        {
            const auto array = _array(p_value);
            const auto count = p_block.m_elems.size(0);
            const auto gauss = p_block.m_cls.m_num_gaussian;
            if (array.numel() == 1)
            {
                return torch::full({count}, array.item<double>(), torch::kDouble);
            }
            if (array.dim() == 1 && array.numel() == gauss)
            {
                if (!(array == array[0]).all().item<bool>())
                {
                    throw std::invalid_argument(p_description + ": Gauss-point variation.");
                }
                return torch::full({count}, array[0].item<double>(), torch::kDouble);
            }
            if (array.sizes() == at::IntArrayRef{count} || array.sizes() == at::IntArrayRef{1, count})
            {
                return array.reshape({count});
            }
            if (array.sizes() == at::IntArrayRef{gauss, count} &&
                (array == array.slice(0, 0, 1)).all().item<bool>())
            {
                return array[0];
            }
            throw std::invalid_argument(p_description + ": unsupported parameter field shape.");
        }
        std::pair<std::string, torch::Tensor> _material(const MaterialsBase &p_material,
                                                        const BaseElement &p_block)
        {
            if (typeid(p_material) == typeid(LinearElastic))
            {
                const auto &material = static_cast<const LinearElastic &>(p_material);
                if (this->m_nlgeom)
                {
                    this->m_notices.insert(
                        "LinearElastic is exported as Abaqus *ELASTIC (same E and nu); its finite-strain law "
                        "differs from torchfea's St Venant-Kirchhoff law.");
                }
                const std::vector<torch::Tensor> fields{_field(material.m_E, p_block, "E"),
                                                        _field(material.m_nu, p_block, "nu")};
                if ((fields[0] <= 0).any().item<bool>() || (fields[1] <= -1).any().item<bool>() ||
                    (fields[1] >= .5).any().item<bool>())
                {
                    throw std::invalid_argument("Elastic material requires E > 0 and -1 < nu < 0.5.");
                }
                return {"LinearElastic", torch::column_stack(fields)};
            }
            if (typeid(p_material) == typeid(NeoHookean))
            {
                const auto &material = static_cast<const NeoHookean &>(p_material);
                const auto mu = _field(material.get_mu(), p_block, "mu");
                const auto bulk = _field(material.get_kappa(), p_block, "kappa");
                return {"NeoHookean", torch::column_stack({mu / 2, _compressibility(bulk)})};
            }
            if (typeid(p_material) == typeid(MooneyRivlin))
            {
                const auto &material = static_cast<const MooneyRivlin &>(p_material);
                return {"MooneyRivlin",
                        torch::column_stack({_field(material.m_c10, p_block, "c10"),
                                             _field(material.m_c01, p_block, "c01"),
                                             _compressibility(_field(material.m_kappa, p_block, "kappa"))})};
            }
            if (typeid(p_material) == typeid(Yeoh))
            {
                const auto &material = static_cast<const Yeoh &>(p_material);
                const auto zeros = torch::zeros({p_block.m_elems.size(0)}, torch::kDouble);
                return {"Yeoh",
                        torch::column_stack(
                            {_field(material.m_c1, p_block, "c1"), _field(material.m_c2, p_block, "c2"),
                             _field(material.m_c3, p_block, "c3"),
                             _compressibility(_field(material.m_kappa, p_block, "kappa")), zeros, zeros})};
            }
            if (typeid(p_material) == typeid(Ogden))
            {
                const auto &material = static_cast<const Ogden &>(p_material);
                const auto mu = _array(material.m_mu).reshape({-1});
                const auto alpha = _array(material.m_alpha).reshape({-1});
                if (mu.numel() != alpha.numel() || mu.numel() < 1 || mu.numel() > 6)
                {
                    throw std::invalid_argument("Abaqus supports one to six Ogden terms.");
                }
                const auto bulk = _field(material.m_kappa, p_block, "kappa");
                std::vector<torch::Tensor> columns;
                for (int64_t i = 0; i < mu.numel(); ++i)
                {
                    columns.push_back(mu[i].expand({p_block.m_elems.size(0)}));
                    columns.push_back(alpha[i].expand({p_block.m_elems.size(0)}));
                }
                columns.push_back(_compressibility(bulk));
                for (int64_t i = 1; i < mu.numel(); ++i)
                {
                    columns.push_back(torch::zeros({p_block.m_elems.size(0)}, torch::kDouble));
                }
                return {"Ogden", torch::column_stack(columns)};
            }
            throw std::invalid_argument("Material has no supported Abaqus mapping.");
        }
        static torch::Tensor _compressibility(const torch::Tensor &p_bulk)
        {
            if ((p_bulk <= 0).any().item<bool>())
            {
                throw std::invalid_argument("Hyperelastic bulk modulus must be positive.");
            }
            return 2. / p_bulk;
        }
        void sections(const BaseElement &p_block, const torch::Tensor &p_ids)
        {
            const auto count = p_ids.numel();
            auto owners = torch::full({count}, -1, torch::kLong);
            const auto &assignments = p_block.m_material_element_indices;
            if (assignments.empty() && p_block.m_materials.size() != 1)
            {
                throw std::invalid_argument("Abaqus export requires one material per element.");
            }
            const auto density = p_block.get_density().defined() ? _density(p_block.get_density(), count)
                                                             : torch::zeros({count}, torch::kDouble);
            const auto names = detail::registered_names(p_block.m_materials, p_block.m_material_order);
            for (size_t index = 0; index < names.size(); ++index)
            {
                const auto &mat_name = names[index];
                const auto &mat = p_block.m_materials.at(mat_name);
                const auto local = assignments.empty()
                                       ? torch::arange(count, torch::kLong)
                                       : assignments.at(mat_name).to(torch::kCPU, torch::kLong).ravel();
                if (!local.numel())
                {
                    continue;
                }
                if ((local < 0).any().item<bool>() || (local >= count).any().item<bool>() ||
                    (owners.index({local}) != -1).any().item<bool>())
                {
                    throw std::invalid_argument("Material assignments overlap or contain invalid indices.");
                }
                owners.index_put_({local}, static_cast<int64_t>(index));
                const auto [keyword, constants] = this->_material(*mat, p_block);
                const auto rows = torch::column_stack({constants.index({local}), density.index({local})});
                std::map<std::vector<double>, std::vector<int64_t>> unique;
                for (int64_t i = 0; i < rows.size(0); ++i)
                {
                    unique[entries<double>(rows[i])].push_back(p_ids[local[i]].item<int64_t>());
                }
                for (const auto &[row, ids] : unique)
                {
                    const auto material_name = this->name("MAT");
                    const auto region_name = this->set("Elset", torch::tensor(ids, torch::kLong));
                    this->comment("Material " + mat_name + ": " + keyword);
                    this->m_model.m_records.push_back(
                        std::make_shared<inp::SolidSection>(region_name, material_name));
                    this->m_material_records.push_back(
                        std::make_shared<inp::MaterialDefinition>(material_name));
                    if (keyword == "LinearElastic")
                    {
                        this->m_material_records.push_back(std::make_shared<inp::Elastic>(row[0], row[1]));
                    }
                    else
                    {
                        const std::string model = keyword == "NeoHookean"     ? "NEO HOOKE"
                                                  : keyword == "MooneyRivlin" ? "MOONEY-RIVLIN"
                                                  : keyword == "Yeoh"         ? "YEOH"
                                                                              : "OGDEN";
                        const int64_t order =
                            keyword == "Ogden" ? static_cast<const Ogden &>(*mat).m_mu.numel() : 1;
                        this->m_material_records.push_back(std::make_shared<inp::Hyperelastic>(
                            model, order, std::vector<double>(row.begin(), row.end() - 1)));
                    }
                    if (row.back() > 0.)
                    {
                        this->m_material_records.push_back(std::make_shared<inp::Density>(row.back()));
                    }
                }
            }
            if ((owners == -1).any().item<bool>())
            {
                throw std::invalid_argument("Every exported solid element needs a material assignment.");
            }
        }
        static torch::Tensor _density(const torch::Tensor &p_value, const int64_t p_count)
        {
            auto array = _array(p_value).reshape({-1});
            if (array.numel() == 1)
            {
                array = array.expand({p_count});
            }
            if (array.numel() != p_count || (array < 0).any().item<bool>())
            {
                throw std::invalid_argument("Density must be non-negative and scalar or element-wise.");
            }
            return array;
        }

        void mesh();
        void couple(const torch::Tensor &p_node_ids, int64_t p_rp_id);
        void constraints();
        void boundary();
        void spring(const std::vector<int64_t> &p_nodes, double p_k, std::optional<int64_t> p_dof = {});
        void penalty(const PenaltyDof &p_load);
        void axial_spring(const BaseLoad &p_load);
        void joint(const PenaltyJoint &p_load);
        void contact(const ContactBase &p_load);
        void loads();
        void step(double p_initial, double p_minimum, double p_maximum, int64_t p_increments);

        const Assembly &m_assembly;
        const bool m_nlgeom;
        const bool m_native_interactions;
        inp::FeaInp m_model;
        int64_t m_next_node = 1;
        int64_t m_next_element = 1;
        int64_t m_name_count = 0;
        std::map<std::string, torch::Tensor> m_node_ids;
        std::map<std::string, std::map<int64_t, int64_t>> m_element_ids;
        std::map<std::pair<std::string, std::string>, std::string> m_block_sets;
        std::map<std::pair<std::string, std::string>, std::string> m_node_sets;
        std::map<std::pair<std::string, std::string>, std::string> m_surfaces;
        std::map<std::string, int64_t> m_rp_ids;
        std::map<std::pair<int64_t, int64_t>, double> m_fixed;
        std::map<std::pair<int64_t, int64_t>, double> m_cload;
        std::map<std::pair<int64_t, std::string>, double> m_dload;
        std::map<std::string, double> m_dsload;
        std::vector<std::shared_ptr<inp::InpRecord>> m_material_records;
        std::set<std::string> m_notices;
        std::set<int64_t> m_coupled_nodes;
        std::set<std::pair<std::string, std::string>> m_contact_pairs;
    };
    void ControllerToInp::mesh()
    {
        for (const auto &[instance_name, instance] : this->m_assembly.m_instances)
        {
            if (instance->m_enabled == false)
            {
                continue;
            }
            const auto &part = this->part(instance_name);
            this->comment("Instance " + instance_name + "; part " + instance->m_part_name);
            const auto nodes = _array(part.m_nodes);
            if (nodes.dim() != 2 || nodes.size(1) != 3 || !nodes.size(0))
            {
                throw std::invalid_argument("Invalid nodes in part '" + instance->m_part_name + "'.");
            }
            const auto matrix = Rotation::from_rotvec(instance->m_rotation).as_matrix();
            const auto dtype = at::promote_types(nodes.scalar_type(), matrix.scalar_type());
            const auto points =
                nodes.to(dtype).matmul(_array(matrix).to(dtype).t()) + _array(instance->m_translation);
            const auto labels =
                torch::arange(this->m_next_node, this->m_next_node + nodes.size(0), torch::kLong);
            this->m_next_node += nodes.size(0);
            this->m_node_ids[instance_name] = labels;
            this->m_model.m_records.push_back(std::make_shared<inp::Nodes>(labels, points));
            this->set("Nset", labels);
            std::map<int64_t, int64_t> mapping;
            std::map<int64_t, int64_t> side_counts;
            for (const auto &[block_name, block] : part.m_elems)
            {
                const auto element_type = element_class_name(*block);
                const auto connectivity = _array(block->m_elems).to(torch::kLong);
                const auto original_ids = _array(block->m_elems_index).to(torch::kLong).reshape({-1});
                if (connectivity.sizes() !=
                    at::IntArrayRef{original_ids.numel(), block->m_cls.m_num_nodes_per_elem})
                {
                    throw std::invalid_argument("Invalid connectivity in '" + block_name + "'.");
                }
                if ((connectivity < 0).any().item<bool>() ||
                    (connectivity >= nodes.size(0)).any().item<bool>())
                {
                    throw std::invalid_argument("Invalid node index in '" + block_name + "'.");
                }
                const auto original = entries<int64_t>(original_ids);
                if ((original_ids < 0).any().item<bool>() ||
                    std::set(original.begin(), original.end()).size() != original.size())
                {
                    throw std::invalid_argument("Invalid or duplicate element IDs in '" + block_name + "'.");
                }
                for (const auto eid : original)
                {
                    if (mapping.contains(eid))
                    {
                        throw std::invalid_argument("Element IDs must be unique within a part.");
                    }
                }
                const auto ids = torch::arange(this->m_next_element,
                                               this->m_next_element + connectivity.size(0), torch::kLong);
                this->m_next_element += connectivity.size(0);
                for (size_t i = 0; i < original.size(); ++i)
                {
                    mapping[original[i]] = ids[i].item<int64_t>();
                    side_counts[original[i]] = block->m_cls.m_num_surfaces;
                }
                if (!ids.numel())
                {
                    continue;
                }
                const auto elset = this->name("BLOCK");
                this->m_block_sets[{instance_name, block_name}] = elset;
                this->m_model.m_records.push_back(
                    std::make_shared<inp::Elements>(element_type, ids, labels.index({connectivity}), elset));
                this->sections(*block, ids);
            }
            if (mapping.empty())
            {
                throw std::invalid_argument("Instance '" + instance_name + "' contains no solid elements.");
            }
            this->m_element_ids[instance_name] = mapping;
            for (const auto &[set_name, indices] : part.m_set_nodes)
            {
                if (_array(indices).numel())
                {
                    this->comment("Node set " + instance_name + "." + set_name);
                    this->m_node_sets[{instance_name, set_name}] =
                        this->set("Nset", this->nodes_in_set(instance_name, set_name));
                }
            }
            for (const auto &[set_name, element_indices] : part.m_set_elements)
            {
                if (_array(element_indices).numel())
                {
                    this->comment("Element set " + instance_name + "." + set_name);
                    std::vector<int64_t> ids;
                    for (const auto i : entries<int64_t>(_array(element_indices)))
                    {
                        ids.push_back(mapping.at(i));
                    }
                    this->set("Elset", torch::tensor(ids, torch::kLong));
                }
            }
            for (const auto &[surface_name, items] : part.m_surfaces.m_surface_dict)
            {
                if (items.empty())
                {
                    continue;
                }
                std::set<std::pair<int64_t, int64_t>> entries_set;
                for (const auto &[element_indices, side] : items)
                {
                    for (const auto eid : entries<int64_t>(_array(element_indices)))
                    {
                        if (!mapping.contains(eid) || side < 0 || side >= side_counts.at(eid))
                        {
                            throw std::invalid_argument("Invalid surface '" + instance_name + "." +
                                                        surface_name + "'.");
                        }
                        entries_set.emplace(mapping.at(eid), side + 1);
                    }
                }
                if (!entries_set.empty())
                {
                    const auto name = this->name("SURF");
                    this->m_surfaces[{instance_name, surface_name}] = name;
                    this->comment("Surface " + instance_name + "." + surface_name);
                    std::vector<inp::SurfaceEntry> entries;
                    for (const auto &[eid, side] : entries_set)
                    {
                        entries.push_back({std::to_string(eid), "S" + std::to_string(side)});
                    }
                    this->m_model.m_records.push_back(
                        std::make_shared<inp::Surface>(name, "ELEMENT", entries));
                }
            }
        }
        if (this->m_node_ids.empty())
        {
            throw std::invalid_argument("No enabled solid instances to export.");
        }
        for (const auto &[name, rp] : this->m_assembly.m_reference_points)
        {
            this->comment("Reference point " + name);
            this->m_rp_ids[name] = this->add_node(rp->m_node);
            this->set("Nset", torch::tensor({this->m_rp_ids.at(name)}, torch::kLong));
        }
    }
    void ControllerToInp::couple(const torch::Tensor &p_node_ids, const int64_t p_rp_id)
    {
        const auto ids = entries<int64_t>(p_node_ids);
        for (const auto id : ids)
        {
            if (this->m_coupled_nodes.contains(id))
            {
                throw std::invalid_argument("Abaqus kinematic couplings cannot share dependent nodes.");
            }
        }
        this->m_coupled_nodes.insert(ids.begin(), ids.end());
        const auto nset = this->set("Nset", p_node_ids);
        const auto surface = this->name("COUPLING_SURF");
        this->m_model.m_records.push_back(
            std::make_shared<inp::Surface>(surface, "NODE", std::vector<inp::SurfaceEntry>{{nset, "1."}}));
        const auto name = this->name("COUPLING");
        this->m_model.m_records.push_back(
            std::make_shared<inp::Coupling>(name, std::to_string(p_rp_id), surface));
        this->m_model.m_records.push_back(std::make_shared<inp::Kinematic>(1, 3));
    }
    void ControllerToInp::constraints()
    {
        for (const auto &[name, constraint] : this->m_assembly.m_constraints)
        {
            if (constraint->m_enabled == false)
            {
                continue;
            }
            this->comment("Constraint " + name);
            const auto &constraint_object = *constraint;
            if (typeid(constraint_object) != typeid(Couple))
            {
                throw std::invalid_argument("Unsupported constraint '" +
                                            std::string(constraint->class_name()) + "'.");
            }
            const auto &c = static_cast<const Couple &>(*constraint);
            this->couple(this->nodes_in_set(c.m_instance_name, c.m_set_nodes_name),
                         this->m_rp_ids.at(c.m_rp_name));
        }
    }
    void ControllerToInp::boundary()
    {
        for (const auto &[name, boundary] : this->m_assembly.m_boundarys)
        {
            if (boundary->m_enabled == false)
            {
                continue;
            }
            std::vector<int64_t> nodes;
            const std::vector<int64_t> *indexDoF;
            int64_t upper;
            const auto &boundary_object = *boundary;
            if (typeid(boundary_object) == typeid(BoundaryConditionRp))
            {
                const auto &b = static_cast<const BoundaryConditionRp &>(*boundary);
                nodes = {this->m_rp_ids.at(b.m_rp_name)};
                upper = 6;
                indexDoF = &b.m_indexDoF;
            }
            else if (typeid(boundary_object) == typeid(BoundaryCondition))
            {
                const auto &b = static_cast<const BoundaryCondition &>(*boundary);
                nodes = entries<int64_t>(this->nodes_in_set(b.m_instance_name, b.m_set_nodes_name));
                for (const auto node : nodes)
                {
                    if (this->m_coupled_nodes.contains(node))
                    {
                        throw std::invalid_argument("Boundary '" + name +
                                                    "' acts on kinematically coupled nodes.");
                    }
                }
                upper = 3;
                indexDoF = &b.m_indexDoF;
            }
            else
            {
                throw std::invalid_argument("Unsupported Abaqus boundary.");
            }
            for (const auto dof : *indexDoF)
            {
                if (dof < 0 || dof >= upper)
                {
                    throw std::invalid_argument("Invalid boundary DoF in '" + name + "'.");
                }
                for (const auto node : nodes)
                {
                    this->m_fixed[{node, dof + 1}] = 0.;
                }
            }
        }
    }
    void ControllerToInp::spring(const std::vector<int64_t> &p_nodes, const double p_k,
                                 const std::optional<int64_t> p_dof)
    {
        if (p_k <= 0)
        {
            throw std::invalid_argument("Spring/penalty stiffness must be positive.");
        }
        const auto eid = this->m_next_element++;
        const auto name = this->name("SPRING");
        const auto spring_type = p_dof ? "SPRING1" : "SPRINGA";
        this->m_model.m_records.push_back(
            std::make_shared<inp::Elements>(spring_type, torch::tensor({eid}, torch::kLong),
                                            torch::tensor(p_nodes, torch::kLong).unsqueeze(0), name));
        this->m_model.m_records.push_back(std::make_shared<inp::Spring>(name, p_k, p_dof));
    }
    void ControllerToInp::penalty(const PenaltyDof &p_load)
    {
        const auto obj = this->m_assembly.get_object(p_load.m_obj_name, p_load.m_obj_type);
        int64_t node;
        int64_t dof;
        if (this->m_assembly.m_reference_points.contains(p_load.m_obj_name) &&
            obj == this->m_assembly.m_reference_points.at(p_load.m_obj_name))
        {
            if (p_load.m_s < 0 || p_load.m_s >= 6)
            {
                throw std::invalid_argument("RP penalty DoF must be in [0, 5].");
            }
            node = this->m_rp_ids.at(p_load.m_obj_name);
            dof = p_load.m_s + 1;
        }
        else if (this->m_assembly.m_instances.contains(p_load.m_obj_name) &&
                 obj == this->m_assembly.m_instances.at(p_load.m_obj_name))
        {
            const auto &labels = this->m_node_ids.at(p_load.m_obj_name);
            if (p_load.m_s < 0 || p_load.m_s >= labels.numel() * 3)
            {
                throw std::invalid_argument("Instance penalty DoF is out of range.");
            }
            node = labels[p_load.m_s / 3].item<int64_t>();
            dof = p_load.m_s % 3 + 1;
        }
        else
        {
            throw std::invalid_argument("PenaltyDof export supports instances and reference points.");
        }
        if (this->m_coupled_nodes.contains(node))
        {
            throw std::invalid_argument("PenaltyDof on coupled nodes must be applied at the RP for export.");
        }
        const auto k = _scalar(p_load.get_k(), "penalty stiffness");
        this->spring({node}, k, dof);
        this->m_cload[{node, dof}] += k * _scalar(p_load.get_target(), "penalty target");
        if (dof > 3 && this->m_nlgeom)
        {
            this->m_notices.insert("Abaqus rotational springs differ from a quadratic rotation-vector "
                                   "penalty at finite rotations.");
        }
    }
    void ControllerToInp::axial_spring(const BaseLoad &p_load)
    {
        const auto *pair = dynamic_cast<const SpringRpRp *>(&p_load);
        const auto *point = dynamic_cast<const SpringRpPoint *>(&p_load);
        const auto a = this->m_rp_ids.at(pair ? pair->m_rp_name1 : point->m_rp_name);
        int64_t b;
        torch::Tensor x1, x2;
        if (pair)
        {
            b = this->m_rp_ids.at(pair->m_rp_name2);
            x1 = _array(this->m_assembly.m_reference_points.at(pair->m_rp_name1)->m_node);
            x2 = _array(this->m_assembly.m_reference_points.at(pair->m_rp_name2)->m_node);
        }
        else
        {
            x1 = _array(this->m_assembly.m_reference_points.at(point->m_rp_name)->m_node);
            x2 = _array(point->m_point);
            b = this->add_node(x2);
            for (int dof = 1; dof < 4; ++dof)
            {
                this->m_fixed[{b, dof}] = 0.;
            }
        }
        const auto length = (x2 - x1).to(torch::kDouble).norm().item<double>();
        const auto rest_length = pair ? pair->get_rest_length() : point->m_rest_length;
        auto rest = rest_length.defined() ? _scalar(rest_length, "rest length") : length;
        if (rest < 0)
        {
            rest = length;
        }
        if (length <= 0 || std::abs(rest - length) > 1e-12 + 1e-10 * std::abs(length))
        {
            throw std::invalid_argument("SPRINGA export requires a nonzero, initially stress-free spring.");
        }
        this->spring({a, b}, _scalar(pair ? pair->get_k() : point->m_k, "spring stiffness"));
    }
    void ControllerToInp::joint(const PenaltyJoint &p_load)
    {
        std::string connection = "JOIN";
        std::optional<std::string> orientation;
        if (typeid(p_load) == typeid(SingleDoFJoint))
        {
            const auto direction =
                _array(static_cast<const SingleDoFJoint &>(p_load).get_free_direction()).to(torch::kDouble);
            const auto translation = direction.slice(0, 0, 3).norm().item<double>();
            const auto rotation = direction.slice(0, 3).norm().item<double>();
            if (translation > 0 && rotation > 0)
            {
                throw std::invalid_argument(
                    "Mixed translation/rotation SingleDoFJoint directions need a screw connector.");
            }
            connection = rotation > 0 ? "HINGE" : "TRANSLATOR";
            auto axis = rotation > 0 ? direction.slice(0, 3) : direction.slice(0, 0, 3);
            axis = axis / axis.norm();
            auto second = torch::eye(3, torch::kDouble)[axis.abs().argmin().item<int64_t>()];
            second -= second.dot(axis) * axis;
            second /= second.norm();
            orientation = this->name("ORIENT");
            this->m_model.m_records.push_back(
                std::make_shared<inp::Orientation>(*orientation, axis_values(axis), axis_values(second)));
        }
        const auto point = _array(p_load.get_connection_point());
        std::vector<int64_t> nodes;
        for (const auto &rp_name : {p_load.m_rp_name1, p_load.m_rp_name2})
        {
            const auto &rp = this->m_assembly.m_reference_points.at(rp_name);
            auto node = this->m_rp_ids.at(rp_name);
            if (!_array(rp->m_node).equal(point))
            {
                const auto anchor = this->add_node(point);
                this->m_model.m_records.push_back(std::make_shared<inp::MultiPointConstraint>(
                    std::vector<inp::MpcValue>{{"BEAM", {std::to_string(anchor), std::to_string(node)}}}));
                node = anchor;
            }
            nodes.push_back(node);
        }
        const auto eid = this->m_next_element++;
        const auto elset = this->name("JOINT");
        this->m_model.m_records.push_back(
            std::make_shared<inp::Elements>("CONN3D2", torch::tensor({eid}, torch::kLong),
                                            torch::tensor(nodes, torch::kLong).unsqueeze(0), elset));
        this->m_model.m_records.push_back(
            std::make_shared<inp::ConnectorSection>(elset, connection, orientation, orientation));
        this->m_notices.insert("native_interactions=True: penalty joints are exported as ideal "
                               "JOIN/HINGE/TRANSLATOR connectors; finite penalty stiffness is not retained.");
    }
    void ControllerToInp::contact(const ContactBase &p_load)
    {
        std::string first, second;
        if (const auto *self = dynamic_cast<const ContactSelf *>(&p_load))
        {
            first = this->m_surfaces.at({self->m_instance_name, self->m_surface_name});
            second = first;
        }
        else
        {
            first = this->m_surfaces.at({p_load.m_instance_name1, p_load.m_surface_name1});
            second = this->m_surfaces.at({p_load.m_instance_name2, p_load.m_surface_name2});
        }
        this->m_contact_pairs.emplace(std::min(first, second), std::max(first, second));
        this->m_notices.insert(
            "Contact and ContactSelf are exported as frictionless hard general contact. Penalty parameters "
            "and self-contact initial exclusion filters are not retained.");
    }
    void ControllerToInp::loads()
    {
        for (const auto &[name, load] : this->m_assembly.m_loads)
        {
            if (load->m_enabled == false)
            {
                continue;
            }
            this->comment("Load " + name + ": " + std::string(load->class_name()));
            const auto &load_object = *load;
            const auto &type = typeid(load_object);
            if (type == typeid(ConcentrateForce) || type == typeid(Moment))
            {
                const auto *force = dynamic_cast<const ConcentrateForce *>(load.get());
                const auto *moment = dynamic_cast<const Moment *>(load.get());
                const auto node = this->m_rp_ids.at(force ? force->m_rp_name : moment->m_rp_name);
                const auto offset = force ? 1 : 4;
                const auto values = entries<double>(_array(force ? force->get_force() : moment->get_moment()));
                if (values.size() != 3)
                {
                    throw std::invalid_argument("Force and moment loads require three components.");
                }
                for (int64_t i = 0; i < 3; ++i)
                {
                    this->m_cload[{node, i + offset}] += values[i];
                }
            }
            else if (type == typeid(Pressure))
            {
                const auto &pressure = static_cast<const Pressure &>(*load);
                this->m_dsload[this->m_surfaces.at({pressure.m_instance_name, pressure.m_surface_set})] +=
                    _scalar(pressure.get_pressure(), "pressure");
            }
            else if (type == typeid(BodyForce))
            {
                const auto &body = static_cast<const BodyForce &>(*load);
                const auto &part = this->part(body.m_instance_name);
                const auto &block = part.m_elems.at(body.m_element_name);
                const auto &mapping = this->m_element_ids.at(body.m_instance_name);
                const auto values = entries<double>(_array(body.get_force_density()));
                if (values.size() != 3)
                {
                    throw std::invalid_argument("Body force requires three components.");
                }
                static constexpr std::array kinds{"BX", "BY", "BZ"};
                for (const auto eid : entries<int64_t>(_array(block->m_elems_index)))
                {
                    for (int i = 0; i < 3; ++i)
                    {
                        this->m_dload[{mapping.at(eid), kinds[i]}] += values[i];
                    }
                }
            }
            else if (type == typeid(PenaltyDof))
            {
                this->penalty(static_cast<const PenaltyDof &>(*load));
            }
            else if (type == typeid(SpringRpRp) || type == typeid(SpringRpPoint))
            {
                this->axial_spring(*load);
            }
            else if (this->m_native_interactions &&
                     (type == typeid(SingleDoFJoint) || type == typeid(SphericalJoint)))
            {
                this->joint(static_cast<const PenaltyJoint &>(*load));
            }
            else if (type == typeid(Contact) || type == typeid(ContactSelf))
            {
                this->contact(static_cast<const ContactBase &>(*load));
            }
            else
            {
                throw std::invalid_argument("Load '" + name + "' (" + std::string(load->class_name()) +
                                            ") has no supported Abaqus mapping.");
            }
        }
    }

    void ControllerToInp::step(const double p_initial, const double p_minimum, const double p_maximum,
                               const int64_t p_increments)
    {
        std::vector<int64_t> ids;
        for (const auto &[instance, mapping] : this->m_element_ids)
        {
            for (const auto &[old, eid] : mapping)
            {
                ids.push_back(eid);
            }
        }
        this->set("Elset", torch::tensor(ids, torch::kLong), "TF_SOLIDS");
        auto &records = this->m_model.m_records;
        records.insert(records.end(), this->m_material_records.begin(), this->m_material_records.end());
        for (const auto &notice : this->m_notices)
        {
            this->comment(notice);
        }
        if (!this->m_contact_pairs.empty())
        {
            const auto interaction = this->name("CONTACT_PROPERTY");
            std::vector<inp::ContactPair> pairs;
            std::vector<inp::ContactProperty> assignments;
            for (const auto &[first, second] : this->m_contact_pairs)
            {
                pairs.push_back({first, second});
                assignments.push_back({first, second, interaction});
            }
            records.push_back(std::make_shared<inp::SurfaceInteraction>(interaction));
            records.push_back(std::make_shared<inp::SurfaceBehavior>());
            records.push_back(std::make_shared<inp::GeneralContact>());
            records.push_back(std::make_shared<inp::ContactInclusions>(pairs));
            records.push_back(std::make_shared<inp::ContactPropertyAssignment>(assignments));
        }
        records.push_back(std::make_shared<inp::StepDefinition>("Static", this->m_nlgeom, p_increments));
        records.push_back(std::make_shared<inp::Static>(p_initial, 1., p_minimum, p_maximum));
        if (!this->m_fixed.empty())
        {
            std::vector<inp::BoundaryValue> values;
            for (const auto &[key, value] : this->m_fixed)
            {
                values.push_back({std::to_string(key.first), key.second, key.second, value});
            }
            records.push_back(std::make_shared<inp::Boundary>(values));
        }
        std::vector<inp::NodalForce> concentrated;
        for (const auto &[key, value] : this->m_cload)
        {
            if (value != 0)
            {
                concentrated.push_back({std::to_string(key.first), key.second, value});
            }
        }
        if (!concentrated.empty())
        {
            records.push_back(std::make_shared<inp::ConcentratedLoad>(concentrated));
        }
        std::vector<inp::DistributedForce> distributed;
        for (const auto &[key, value] : this->m_dload)
        {
            if (value != 0)
            {
                distributed.push_back({std::to_string(key.first), key.second, value});
            }
        }
        if (!distributed.empty())
        {
            records.push_back(std::make_shared<inp::DistributedLoad>(distributed));
        }
        std::vector<inp::DistributedForce> pressure;
        for (const auto &[surface, value] : this->m_dsload)
        {
            if (value != 0)
            {
                pressure.push_back({surface, "P", value});
            }
        }
        if (!pressure.empty())
        {
            records.push_back(std::make_shared<inp::SurfaceLoad>(pressure));
        }
        records.push_back(std::make_shared<inp::Output>());
        records.push_back(std::make_shared<inp::NodeOutput>());
        records.push_back(
            std::make_shared<inp::ElementOutput>(std::vector<std::string>{"S", "E"}, "TF_SOLIDS"));
        records.push_back(std::make_shared<inp::RawRecord>("END STEP", "*End Step\n"));
    }

    inp::FeaInp controller_to_inp(const FEAController &p_controller, const bool p_nlgeom,
                                   const double p_initial_increment, const double p_minimum_increment,
                                   const double p_maximum_increment, const int64_t p_maximum_increments,
                                   const bool p_native_interactions)
    {
        if (!p_controller.m_assembly)
        {
            throw std::invalid_argument("The controller has no assembly.");
        }
        if (const auto *solver = p_controller.m_solver.get();
            solver && typeid(*solver) != typeid(StaticImplicitSolver))
        {
            throw std::invalid_argument("INP job export currently supports static implicit analyses.");
        }
        if (!(0 < p_minimum_increment && p_minimum_increment <= p_initial_increment &&
              p_initial_increment <= p_maximum_increment && p_maximum_increment <= 1))
        {
            throw std::invalid_argument("Require 0 < minimum <= initial <= maximum increment <= 1.");
        }
        if (p_maximum_increments < 1)
        {
            throw std::invalid_argument("maximum_increments must be a positive integer.");
        }
        ControllerToInp deck(p_controller, p_nlgeom, p_native_interactions);
        deck.write({"*Heading", "torchfea static analysis",
                    "** Units are inherited from the model; no unit conversion is performed.",
                    "** Flat assembly: instance transforms are included in nodal coordinates.",
                    "*Preprint, echo=NO, model=NO, history=NO, contact=NO"});
        deck.mesh();
        deck.constraints();
        deck.boundary();
        deck.loads();
        deck.step(p_initial_increment, p_minimum_increment, p_maximum_increment, p_maximum_increments);
        for (const auto &notice : deck.m_notices)
        {
            TORCH_WARN(notice);
        }
        deck.m_model.refresh_views();
        return std::move(deck.m_model);
    }
} // namespace torchfea
