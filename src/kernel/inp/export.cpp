#include "inp/export.h"

#include "assembly/boundarys/boundary_condition_rp.h"
#include "assembly/constraints/couple.h"
#include "assembly/loads/body_force.h"
#include "assembly/loads/concentrate_force.h"
#include "assembly/loads/moment.h"
#include "assembly/loads/pressure.h"
#include "assembly/loads/contact.h"
#include "assembly/loads/contact_self.h"
#include "assembly/loads/penalty_dof.h"
#include "assembly/loads/single_dof_joint.h"
#include "assembly/loads/spherical_joint.h"
#include "assembly/loads/spring_rp_point.h"
#include "assembly/loads/spring_rp_rp.h"
#include "inp/parse.h"
#include "inp/material.h"
#include "part/elements/dimension3/c3d10.h"
#include "part/elements/dimension3/c3d15.h"
#include "part/elements/dimension3/c3d20.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/dimension3/c3d6.h"
#include "part/elements/dimension3/c3d8.h"
#include "utils/rotation.h"

#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <set>
#include <tuple>

namespace torchfea::inp
{
    namespace
    {
        /// Copies finite model input values into independent CPU float64 output storage.
        ///
        /// @param[in] p_value Floating source input tensor.
        /// @return Detached independent numeric tensor on CPU.
        torch::Tensor numeric(const torch::Tensor &p_value)
        {
            TORCH_CHECK(p_value.defined() && p_value.is_floating_point(),
                        "INP export requires floating inputs.");
            const auto value = p_value.detach().to(torch::kCPU, torch::kDouble).clone();
            TORCH_CHECK(value.isfinite().all().item<bool>(), "INP export requires finite numeric inputs.");
            return value;
        }

        /// Copies a three-component vector into an Abaqus numeric record.
        ///
        /// @param[in] p_value Coordinate or placement vector with three components.
        /// @return Independent standard array of Cartesian components.
        std::array<double, 3> vector_values(const torch::Tensor &p_value)
        {
            const auto value = numeric(p_value).reshape({3});
            return {value[0].item<double>(), value[1].item<double>(), value[2].item<double>()};
        }

        /// Converts native zero-based node rows or element labels to Abaqus set members.
        ///
        /// @param[in] p_values Native indices or labels.
        /// @return Decimal Abaqus labels, each shifted by one.
        std::vector<std::string> set_members(const std::vector<int64_t> &p_values)
        {
            std::vector<std::string> members;
            for (const auto value : p_values)
            {
                TORCH_CHECK(value >= 0 && value < std::numeric_limits<int64_t>::max(),
                            "Invalid native mesh label.");
                members.push_back(std::to_string(value + 1));
            }
            return members;
        }

        /// Identifies supported solid interpolation without consulting calculation caches.
        ///
        /// @param[in] p_element Source element block.
        /// @return Abaqus element type name.
        std::string element_type(const BaseElement &p_element)
        {
            if (dynamic_cast<const C3D4 *>(&p_element))
            {
                return "C3D4";
            }
            if (dynamic_cast<const C3D6 *>(&p_element))
            {
                return "C3D6";
            }
            if (dynamic_cast<const C3D8 *>(&p_element))
            {
                return "C3D8";
            }
            if (dynamic_cast<const C3D10 *>(&p_element))
            {
                return "C3D10";
            }
            if (dynamic_cast<const C3D15 *>(&p_element))
            {
                return "C3D15";
            }
            if (dynamic_cast<const C3D20 *>(&p_element))
            {
                return "C3D20";
            }
            TORCH_CHECK(false, "Unsupported solid type in INP export.");
        }

        /// Reduces a native material field to constants uniform within each element.
        ///
        /// @param[in] p_value Scalar or integration-point-broadcastable material input.
        /// @param[in] p_count Element count.
        /// @param[in] p_quadrature Integration points per element.
        /// @return Independent per-element parameter vector.
        torch::Tensor element_field(const torch::Tensor &p_value, const int64_t p_count,
                                    const int64_t p_quadrature)
        {
            auto field = numeric(p_value);
            if (field.dim() == 1 && field.numel() == p_count && p_count != p_quadrature)
            {
                field = field.unsqueeze(1);
            }
            const auto values = torch::broadcast_to(field, {p_count, p_quadrature});
            TORCH_CHECK((values == values.slice(1, 0, 1)).all().item<bool>(),
                        "INP material export requires constants uniform within each element.");
            return values.select(1, 0).clone();
        }

        /// Builds an Abaqus document directly from model inputs and static targets.
        class ControllerToInp
        {
        public:
            /// Borrows the source controller and records requested Abaqus step defaults.
            ///
            /// @param[in] p_controller Model and solver inputs to export.
            /// @param[in] p_assembly Model supplying component parameter values.
            /// @param[in] p_nlgeom Geometric nonlinearity flag for exported steps.
            /// @param[in] p_defaults Exported continuation settings.
            /// @param[in] p_maximum_increments Accepted increment limit for exported steps.
            /// @param[in] p_native_interactions Permit replacing penalty joints with ideal connectors.
            ControllerToInp(const FEAController &p_controller, const torchfea::Assembly &p_assembly, const bool p_nlgeom,
                            const StaticOptions p_defaults, const int64_t p_maximum_increments,
                            const bool p_native_interactions)
                : m_controller(p_controller), m_assembly(p_assembly), m_assembly_def(p_assembly.get_definition()),
                  m_nlgeom(p_nlgeom), m_maximum_increments(p_maximum_increments), m_defaults(p_defaults),
                  m_native_interactions(p_native_interactions)
            {
            }

            /// Converts the undeformed parts, assembly conditions and ordered work conditions.
            ///
            /// @return Owned Abaqus job records.
            RecordList build()
            {
                this->m_records = text::parse("*Heading\nTorchFEA static analysis\n"
                                              "** Coordinates and constants use the model's original units.\n"
                                              "*Preprint,echo=NO,model=NO,history=NO,contact=NO\n");
                const auto include_surface = [&](const std::string &p_instance, const std::string &p_surface)
                {
                    if (p_surface == torchfea::Part::m_exterior_name)
                    {
                        this->m_exterior_parts.insert(this->m_assembly_def.get_instances().at(p_instance)->m_part_name);
                    }
                };
                for (const auto &[name, load] : this->m_assembly_def.get_loads())
                {
                    if (const auto *pressure = dynamic_cast<const PressureDefinition *>(load.get()))
                    {
                        include_surface(pressure->m_instance_name, pressure->m_surface_name);
                    }
                    else if (const auto *pair = dynamic_cast<const ContactDefinition *>(load.get()))
                    {
                        include_surface(pair->m_instance_name1, pair->m_surface_name1);
                        include_surface(pair->m_instance_name2, pair->m_surface_name2);
                    }
                    else if (const auto *self = dynamic_cast<const ContactSelfDefinition *>(load.get()))
                    {
                        include_surface(self->m_instance_name, self->m_surface_name);
                    }
                }
                for (const auto &[name, part] : this->m_assembly_def.get_parts())
                {
                    this->_part(name, this->m_assembly.get_part(name));
                }
                for (auto &material : this->m_materials)
                {
                    this->m_records.m_records.push_back(std::move(material));
                }
                this->_assembly();
                for (const auto &notice : this->m_notices)
                {
                    this->m_records.emplace<RawRecord>("", "** " + notice + "\n");
                }
                if (!this->m_contact_pairs.empty())
                {
                    const auto property = this->_new_name("CONTACT_PROPERTY");
                    this->m_records.emplace<SurfaceInteraction>(property);
                    this->m_records.emplace<SurfaceBehavior>();
                    this->m_records.emplace<GeneralContact>();
                    auto &pairs = this->m_records.emplace<ContactInclusions>();
                    auto &properties = this->m_records.emplace<ContactPropertyAssignment>();
                    for (const auto &[first, second] : this->m_contact_pairs)
                    {
                        pairs.m_pairs.push_back({first, second});
                        properties.m_assignments.push_back({first, second, property});
                    }
                }
                this->_steps();
                return std::move(this->m_records);
            }

        private:
            const FEAController &m_controller;       ///< Borrowed native model and static solver.
            const torchfea::Assembly &m_assembly; ///< Model supplying current component parameters.
            const AssemblyDefinition &m_assembly_def;  ///< Borrowed assembly inputs.
            const bool m_nlgeom;                     ///< Exported geometric nonlinearity flag.
            const int64_t m_maximum_increments;      ///< Exported accepted increment limit.
            const StaticOptions m_defaults;          ///< Explicit fallback continuation controls.
            const bool m_native_interactions; ///< Explicit opt-in for ideal Abaqus connectors.
            int64_t m_link_id = 0; ///< Last assembly-level connector or spring element label.
            std::map<std::string, int64_t> m_node_counts; ///< Node count of each exported part.
            std::set<std::pair<std::string, int64_t>> m_coupled_nodes; ///< Dependent instance rows.
            std::map<std::string, std::pair<std::string, int64_t>> m_penalties; ///< CLOAD targets by penalty.
            std::set<std::pair<std::string, std::string>> m_contact_pairs; ///< Unordered surface pairs.
            std::set<std::string> m_exterior_parts; ///< Parts whose automatic exterior is referenced.
            std::set<std::string> m_notices; ///< Conversion notes included once per job.
            RecordList m_records;                    ///< Owned document under construction.
            std::map<std::string, std::map<std::string, int64_t>>
                m_offsets; ///< First one-based INP label of each part and element block.
            int64_t m_name_count = 0;  ///< Counter for generated material, section and coupling names.
            std::map<std::pair<std::string, std::vector<double>>, std::string>
                m_material_names;  ///< Deduplicated constitutive constants.
            std::vector<std::unique_ptr<Material>>
                m_materials;                                ///< Material records emitted after the parts.
            std::map<std::string, int64_t> m_point_labels;  ///< Assembly-level reference node labels.
            std::set<std::string> m_generated_names;        ///< Names already reserved for generated records.

            /// Allocates an ASCII record name independent of user-provided display names.
            ///
            /// @param[in] p_prefix Role of the generated record.
            /// @return Unique generated Abaqus identifier.
            std::string _new_name(const std::string &p_prefix)
            {
                std::string name;
                do
                {
                    name = "TF_" + p_prefix + "_" + std::to_string(++this->m_name_count);
                } while (!this->m_generated_names.insert(name).second);
                return name;
            }

            /// Creates or reuses a material record for uniform element constants.
            ///
            /// @param[in] p_type Supported constitutive law name.
            /// @param[in] p_values Uniform material constants in native parameter order.
            /// @return Material name referenced by a solid section.
            std::string _material(const std::string &p_type, const std::vector<double> &p_values)
            {
                const auto key = std::pair{p_type, p_values};
                if (const auto found = this->m_material_names.find(key); found != this->m_material_names.end())
                {
                    return found->second;
                }
                const auto name = this->_new_name(p_type);
                auto material = export_material(name, p_type, p_values);
                if (p_type == "NeoHookeanLnJ" || p_type == "Gent")
                {
                    this->m_notices.insert("Use Abaqus/Standard with user=torchfea_uhyper.for for USER hyperelasticity.");
                }
                this->m_material_names.emplace(key, name);
                this->m_materials.push_back(std::move(material));
                return name;
            }

            /// Exports a shared reference part, renumbering elements, named sets and Abaqus face numbers.
            ///
            /// @param[in] p_name Part registry name.
            /// @param[in] p_part Source model whose inputs are exported.
            void _part(const std::string &p_name, const torchfea::Part &p_part)
            {
                auto &part = this->m_records.emplace<Part>(p_name);
                const auto [coordinates, node_sets] = p_part.get_reference_mesh(torch::kCPU);
                const auto nodes = numeric(coordinates);
                this->m_node_counts.emplace(p_name, nodes.size(0));
                for (const auto &[name, constraint] : this->m_assembly_def.get_constraints())
                {
                    const auto *couple = dynamic_cast<const CoupleDefinition *>(constraint.get());
                    if (couple && this->m_assembly_def.get_instances().at(couple->m_instance_name)->m_part_name == p_name)
                    {
                        for (const auto row : node_sets.at(couple->m_node_set_name))
                        {
                            TORCH_CHECK(this->m_coupled_nodes.emplace(couple->m_instance_name, row).second,
                                        "Multiple kinematic couplings share a dependent node: ", name);
                        }
                    }
                }
                const auto &definition = p_part.get_definition();
                part.m_content.emplace<Nodes>(torch::arange(1, nodes.size(0) + 1, torch::kLong), nodes);
                for (const auto &[name, rows] : node_sets)
                {
                    this->m_generated_names.insert(name);
                    part.m_content.emplace<NodeSet>(name, set_members(rows));
                }
                auto &offsets = this->m_offsets[p_name];
                int64_t next = 1;
                for (const auto &[name, block] : definition.get_elements())
                {
                    offsets.emplace(name, next);
                    next += static_cast<int64_t>(block->m_elems.size());
                }
                for (const auto &[name, inputs] : definition.get_elements())
                {
                    const auto &element = p_part.get_element(name);
                    const auto &block = element.get_definition();
                    const auto *solid = dynamic_cast<const Element3D *>(&element);
                    TORCH_CHECK(solid, "Missing supported solid element: ", name);
                    TORCH_CHECK(solid->get_definition().get_energies().empty(),
                                "INP cannot represent element energies on block: ", name);
                    std::vector<int64_t> connectivity;
                    for (const auto &row : block.m_elems)
                    {
                        for (const auto node : row)
                        {
                            TORCH_CHECK(node >= 0 && node < nodes.size(0), "Invalid solid node index.");
                            connectivity.push_back(node + 1);
                        }
                    }
                    const auto count = static_cast<int64_t>(block.m_elems.size());
                    const auto offset = offsets.at(name);
                    const auto width =
                        block.m_elems.empty() ? 0 : static_cast<int64_t>(block.m_elems.front().size());
                    if (!count)
                    {
                        continue;
                    }
                    part.m_content.emplace<Elements>(
                        element_type(element), torch::arange(offset, offset + count, torch::kLong),
                        torch::tensor(connectivity, torch::kLong).reshape({count, width}));
                    const auto quadrature = solid->quadrature().m_weights.numel();
                    std::vector<bool> assigned(count, false);
                    for (const auto &[material_name, material_def] : block.get_materials())
                    {
                        const auto region = block.get_material_element_indices().find(material_name);
                        const bool full = region == block.get_material_element_indices().end();
                        const auto size = full ? count : static_cast<int64_t>(region->second.size());
                        if (!size)
                        {
                            continue;
                        }
                        auto [type, fields] = material_fields(solid->get_material(material_name));
                        for (auto &field : fields)
                        {
                            field = element_field(field, size, quadrature).contiguous();
                        }
                        std::map<std::vector<double>, std::vector<std::string>> regions;
                        std::vector<double> values(fields.size());
                        for (int64_t row = 0; row < size; ++row)
                        {
                            const auto local = full ? row : region->second.at(row);
                            TORCH_CHECK(!assigned.at(local), "INP cannot encode superposed materials. Use .tfea instead.");
                            assigned[local] = true;
                            for (size_t i = 0; i < fields.size(); ++i)
                            {
                                values[i] = fields[i].data_ptr<double>()[row];
                            }
                            regions[values].push_back(std::to_string(offset + local));
                        }
                        for (const auto &[constants, members] : regions)
                        {
                            const auto set = this->_new_name("Section");
                            part.m_content.emplace<ElementSet>(set, members);
                            part.m_content.emplace<SolidSection>(
                                set, this->_material(type, constants));
                        }
                    }
                }
                // Emit the derived exterior only if an assembly load references it.
                if (this->m_exterior_parts.contains(p_name))
                {
                    const auto &exterior = p_part.get_surface(torchfea::Part::m_exterior_name).get_definition();
                    std::vector<SurfaceEntry> entries;
                    for (const auto &[block, rows, face] : exterior.m_groups)
                    {
                        std::vector<std::string> members;
                        for (const auto row : rows)
                        {
                            members.push_back(std::to_string(offsets.at(block) + row));
                        }
                        const auto set = this->_new_name("Exterior");
                        part.m_content.emplace<ElementSet>(set, members);
                        entries.push_back({set, "S" + std::to_string(face + 1), {}});
                    }
                    TORCH_CHECK(!entries.empty(), "Cannot export a load on an empty part exterior.");
                    part.m_content.emplace<Surface>(torchfea::Part::m_exterior_name, "ELEMENT", entries);
                }
                for (const auto &[name, surface] : definition.get_surfaces())
                {
                    std::vector<SurfaceEntry> entries;
                    for (const auto &[block, rows, face] : surface->m_groups)
                    {
                        for (const auto row : rows)
                        {
                            entries.push_back({std::to_string(offsets.at(block) + row), "S" + std::to_string(face + 1), {}});
                        }
                    }
                    part.m_content.emplace<Surface>(name, "ELEMENT", entries);
                }
            }

            /// @param[in] p_name Registered interaction.
            /// @param[in] p_step Solver step containing the absolute inputs.
            /// @return Concrete targets of this interaction for one step.
            const LoadParameters &_target(const std::string &p_name, const std::string &p_step) const
            {
                const auto &loads = this->m_controller.get_solver().get_step(p_step).m_load_parameters;
                TORCH_CHECK(loads.contains(p_name) && loads.at(p_name), "Missing parameters for ", p_name,
                            " in step ", p_step);
                return *loads.at(p_name);
            }

            /// @param[in] p_instance Placed part.
            /// @param[in] p_name Part surface.
            /// @return Qualified surface name in the Abaqus assembly.
            std::string _surface(const std::string &p_instance, const std::string &p_name) const
            {
                const auto &part = this->m_assembly_def.get_instances().at(p_instance)->m_part_name;
                TORCH_CHECK(p_name == torchfea::Part::m_exterior_name ||
                                this->m_assembly_def.get_parts().at(part)->get_surfaces().contains(p_name),
                            "Unknown contact surface: ", p_instance, ".", p_name);
                return p_instance + "." + p_name;
            }

            /// @param[in,out] p_records Assembly-level element and property records.
            /// @param[in] p_load Penalty definition selecting one full coordinate.
            /// @param[in] p_name Registered load name.
            /// @param[in] p_steps All steps sharing the same scalar spring.
            void _penalty(RecordList &p_records, const PenaltyDofDefinition &p_load, const std::string &p_name,
                          const std::vector<std::string> &p_steps)
            {
                const auto &name = p_load.m_obj_name;
                const auto rp = this->m_point_labels.contains(name);
                TORCH_CHECK(p_load.m_obj_type == "auto" || p_load.m_obj_type == (rp ? "rp" : "instance"),
                            "Invalid penalty object type for ", name);
                TORCH_CHECK(p_load.m_local_dof >= 0 && (!rp || p_load.m_local_dof < 6), "Penalty coordinate out of range: ", name);
                const auto node = rp ? this->m_point_labels.at(name) : p_load.m_local_dof / 3 + 1;
                const auto dof = rp ? p_load.m_local_dof + 1 : p_load.m_local_dof % 3 + 1;
                if (!rp)
                {
                    const auto &part = this->m_assembly_def.get_instances().at(name)->m_part_name;
                    TORCH_CHECK(node <= this->m_node_counts.at(part), "Instance penalty coordinate out of range.");
                    TORCH_CHECK(!this->m_coupled_nodes.contains({name, node - 1}),
                                "Apply a coupled node penalty to the reference point instead.");
                }
                const auto stiffness = [&](const std::string &p_step)
                {
                    const auto &values = dynamic_cast<const PenaltyDofParameters &>(this->_target(p_name, p_step));
                    return numeric(values.m_k).item<double>();
                };
                const auto k = stiffness(p_steps.front());
                TORCH_CHECK(k > 0., "Penalty stiffness must be positive.");
                for (const auto &step : p_steps)
                {
                    TORCH_CHECK(stiffness(step) == k, "SPRING1 stiffness cannot change between steps: ", p_name);
                }
                const auto set = this->_new_name("PENALTY");
                auto &element =
                    p_records.emplace<Elements>("SPRING1", torch::tensor({++this->m_link_id}, torch::kLong),
                                                torch::tensor({node}, torch::kLong).reshape({1, 1}), set);
                if (!rp)
                {
                    element.m_node_instance = name;
                }
                p_records.emplace<Spring>(set, k, dof);
                const auto target = (rp ? "" : name + ".") + std::to_string(node);
                this->m_penalties.emplace(p_name, std::pair{target, dof});
                if (dof > 3 && this->m_nlgeom)
                {
                    this->m_notices.insert(
                        "Rotational SPRING1 may differ from a rotation-vector penalty at finite rotations.");
                }
            }

            /// @param[in,out] p_records Assembly containing the new axial spring.
            /// @param[in,out] p_nodes Reference coordinates, including generated fixed endpoints.
            /// @param[in,out] p_fixed Zero translations for fixed endpoints.
            /// @param[in] p_load One of the two axial spring definitions.
            /// @param[in] p_name Registered load name.
            /// @param[in] p_steps Steps sharing the spring geometry and stiffness.
            void _axial_spring(RecordList &p_records, std::vector<torch::Tensor> &p_nodes,
                               std::vector<BoundaryValue> &p_fixed, const LoadDefinition &p_load,
                               const std::string &p_name, const std::vector<std::string> &p_steps)
            {
                const auto *pair = dynamic_cast<const SpringRpRpDefinition *>(&p_load);
                const auto &first =
                    pair ? pair->m_rp_name1 : dynamic_cast<const SpringRpPointDefinition &>(p_load).m_rp_name;
                const auto a = this->m_point_labels.at(first);
                int64_t b = pair ? this->m_point_labels.at(pair->m_rp_name2) : 0;
                double k = 0.;
                for (const auto &step : p_steps)
                {
                    const auto &inputs = this->_target(p_name, step);
                    torch::Tensor rest;
                    double stiffness;
                    if (pair)
                    {
                        const auto &values = dynamic_cast<const SpringRpRpParameters &>(inputs);
                        rest = values.m_rest_length;
                        stiffness = numeric(values.m_k).item<double>();
                    }
                    else
                    {
                        const auto &values = dynamic_cast<const SpringRpPointParameters &>(inputs);
                        rest = values.m_rest_length;
                        stiffness = numeric(values.m_k).item<double>();
                        const auto point = numeric(values.m_point).reshape({3});
                        if (!b)
                        {
                            p_nodes.push_back(point);
                            b = static_cast<int64_t>(p_nodes.size());
                            p_records.emplace<NodeSet>(this->_new_name("FIXED_POINT"),
                                                       std::vector<std::string>{std::to_string(b)});
                            p_fixed.push_back({std::to_string(b), 1, 3, 0.});
                        }
                        TORCH_CHECK(p_nodes.at(b - 1).equal(point), "Fixed spring endpoint changes: ", p_name);
                    }
                    TORCH_CHECK(stiffness > 0. && (k == 0. || k == stiffness),
                                "SPRINGA needs positive, step-independent stiffness: ", p_name);
                    k = stiffness;
                    const auto length = (p_nodes.at(b - 1) - p_nodes.at(a - 1)).norm().item<double>();
                    const auto relaxed = rest.defined() ? numeric(rest).item<double>() : length;
                    TORCH_CHECK(length > 0. &&
                                    (relaxed < 0. || std::abs(relaxed - length) <= 1e-12 + 1e-10 * length),
                                "SPRINGA requires a nonzero, initially stress-free spring: ", p_name);
                }
                const auto set = this->_new_name(pair ? "SPRING" : "SPRING_POINT");
                p_records.emplace<Elements>("SPRINGA", torch::tensor({++this->m_link_id}, torch::kLong),
                                            torch::tensor({a, b}, torch::kLong).reshape({1, 2}), set);
                p_records.emplace<Spring>(set, k);
            }

            /// @param[in,out] p_records Assembly orientation, anchor MPCs and connector.
            /// @param[in,out] p_nodes Reference coordinates including generated anchors.
            /// @param[in] p_load Joint reference points.
            /// @param[in] p_name Registered joint name.
            /// @param[in] p_steps Steps using the same joint geometry.
            void _joint(RecordList &p_records, std::vector<torch::Tensor> &p_nodes,
                        const PenaltyJointDefinition &p_load, const std::string &p_name,
                        const std::vector<std::string> &p_steps)
            {
                TORCH_CHECK(this->m_native_interactions,
                            "Ideal joint export requires p_native_interactions=true: ", p_name);
                TORCH_CHECK(p_load.m_rp_name1 != p_load.m_rp_name2,
                            "A joint needs two distinct reference points.");
                const bool single = dynamic_cast<const SingleDoFJointDefinition *>(&p_load);
                std::string connection = "JOIN";
                torch::Tensor point, axis;
                for (const auto &step : p_steps)
                {
                    const auto &inputs = this->_target(p_name, step);
                    const auto *motion = dynamic_cast<const SingleDoFJointParameters *>(&inputs);
                    const auto *ball = dynamic_cast<const SphericalJointParameters *>(&inputs);
                    TORCH_CHECK((single && motion) || (!single && ball), "Invalid joint parameters: ", p_name);
                    const auto current =
                        numeric(single ? motion->m_connection_point : ball->m_connection_point).reshape({3});
                    TORCH_CHECK(!point.defined() || point.equal(current), "Joint position changes: ", p_name);
                    point = current;
                    if (motion)
                    {
                        const auto direction = numeric(motion->m_free_direction).reshape({2, 3});
                        const bool translation = direction[0].norm().item<double>() > 0.;
                        const bool rotation = direction[1].norm().item<double>() > 0.;
                        TORCH_CHECK(translation != rotation,
                                    "A connector requires a nonzero pure translation or pure rotation: ", p_name);
                        const auto vector = direction[rotation ? 1 : 0];
                        const auto unit = vector / vector.norm();
                        const std::string kind = rotation ? "HINGE" : "TRANSLATOR";
                        TORCH_CHECK(!axis.defined() ||
                                        (connection == kind && axis.dot(unit).abs().item<double>() > 1. - 1e-12),
                                    "Joint direction changes: ", p_name);
                        connection = kind;
                        axis = unit;
                    }
                }
                std::optional<std::string> orientation;
                if (axis.defined())
                {
                    const auto basis = torch::eye(3, torch::kDouble)[axis.abs().argmin().item<int64_t>()];
                    const auto second = basis - basis.dot(axis) * axis;
                    orientation = this->_new_name("ORIENT");
                    p_records.emplace<Orientation>(*orientation, vector_values(axis),
                                                   vector_values(second / second.norm()));
                }
                std::vector<int64_t> nodes;
                for (const auto &name : {p_load.m_rp_name1, p_load.m_rp_name2})
                {
                    auto label = this->m_point_labels.at(name);
                    if (!p_nodes.at(label - 1).equal(point))
                    {
                        p_nodes.push_back(point);
                        const auto anchor = static_cast<int64_t>(p_nodes.size());
                        p_records.emplace<MultiPointConstraint>(
                            std::vector<MpcValue>{{"BEAM", {std::to_string(anchor), std::to_string(label)}}});
                        label = anchor;
                    }
                    nodes.push_back(label);
                }
                const auto set = this->_new_name("JOINT");
                p_records.emplace<Elements>("CONN3D2", torch::tensor({++this->m_link_id}, torch::kLong),
                                            torch::tensor(nodes, torch::kLong).reshape({1, 2}), set);
                p_records.emplace<ConnectorSection>(set, connection, orientation, orientation);
                this->m_notices.insert("Ideal JOIN/HINGE/TRANSLATOR connectors omit the joint penalty stiffness.");
            }

            /// @param[in,out] p_records Assembly-level interaction records.
            /// @param[in,out] p_nodes Original and auxiliary reference coordinates.
            /// @param[in,out] p_fixed Extra fixed endpoint translations.
            void _interactions(RecordList &p_records, std::vector<torch::Tensor> &p_nodes,
                               std::vector<BoundaryValue> &p_fixed)
            {
                const auto steps = this->m_controller.get_solver().get_step_names();
                TORCH_CHECK(!steps.empty() || this->m_assembly_def.get_loads().empty(),
                            "Define work conditions before exporting loaded analysis.");
                for (const auto &[name, load] : this->m_assembly_def.get_loads())
                {
                    if (const auto *penalty = dynamic_cast<const PenaltyDofDefinition *>(load.get()))
                    {
                        this->_penalty(p_records, *penalty, name, steps);
                    }
                    else if (dynamic_cast<const SpringRpRpDefinition *>(load.get()) ||
                             dynamic_cast<const SpringRpPointDefinition *>(load.get()))
                    {
                        this->_axial_spring(p_records, p_nodes, p_fixed, *load, name, steps);
                    }
                    else if (const auto *joint = dynamic_cast<const PenaltyJointDefinition *>(load.get()))
                    {
                        this->_joint(p_records, p_nodes, *joint, name, steps);
                    }
                    else if (const auto *contact = dynamic_cast<const ContactDefinition *>(load.get()))
                    {
                        const auto a = this->_surface(contact->m_instance_name1, contact->m_surface_name1);
                        const auto b = this->_surface(contact->m_instance_name2, contact->m_surface_name2);
                        this->m_contact_pairs.emplace(std::min(a, b), std::max(a, b));
                    }
                    else if (const auto *self = dynamic_cast<const ContactSelfDefinition *>(load.get()))
                    {
                        const auto surface = this->_surface(self->m_instance_name, self->m_surface_name);
                        this->m_contact_pairs.emplace(surface, surface);
                    }
                }
                if (!this->m_contact_pairs.empty())
                {
                    this->m_notices.insert(
                        "Frictionless hard contact omits penalty parameters and initial self-contact exclusions.");
                }
            }

            /// Exports placed instances, reference nodes, rigid couplings and fixed zero boundaries.
            void _assembly()
            {
                auto &assembly = this->m_records.emplace<Assembly>("Assembly");
                for (const auto &[name, inputs] : this->m_assembly_def.get_instances())
                {
                    const auto parameters = this->m_assembly.get_instance(name).get_parameters();
                    const auto translation = parameters.m_translation.defined()
                                                 ? numeric(parameters.m_translation)
                                                 : torch::zeros({3}, torch::kDouble);
                    const auto rotation = parameters.m_rotation.defined() ? numeric(parameters.m_rotation)
                                                                          : torch::zeros({3}, torch::kDouble);
                    const auto angle = rotation.norm().item<double>();
                    const auto matrix = Rotation::from_rotvec(rotation).as_matrix();
                    std::optional<std::array<double, 7>> axis;
                    if (angle > 0)
                    {
                        const auto direction = vector_values(rotation / angle);
                        axis = std::array<double, 7>{0.,
                                                     0.,
                                                     0.,
                                                     direction[0],
                                                     direction[1],
                                                     direction[2],
                                                     angle * 180. / std::numbers::pi};
                    }
                    assembly.m_content.emplace<Instance>(name,
                                                         inputs->m_part_name,
                                                         vector_values(matrix.t().matmul(translation)), axis);
                }
                std::vector<torch::Tensor> coordinates;
                for (const auto &[name, inputs] : this->m_assembly_def.get_reference_points())
                {
                    const auto label = static_cast<int64_t>(coordinates.size()) + 1;
                    this->m_generated_names.insert(name);
                    this->m_point_labels.emplace(name, label);
                    coordinates.push_back(
                        numeric(this->m_assembly.get_reference_point(name).get_parameters().m_node).reshape({3}));
                }
                RecordList links;
                std::vector<BoundaryValue> boundaries;
                this->_interactions(links, coordinates, boundaries);
                if (!coordinates.empty())
                {
                    const auto count = static_cast<int64_t>(coordinates.size());
                    assembly.m_content.emplace<Nodes>(torch::arange(1, count + 1, torch::kLong),
                                                      torch::stack(coordinates));
                }
                for (const auto &[name, label] : this->m_point_labels)
                {
                    assembly.m_content.emplace<NodeSet>(name,
                                                        std::vector<std::string>{std::to_string(label)});
                }
                for (const auto &[name, inputs] : this->m_assembly_def.get_constraints())
                {
                    const auto *couple = dynamic_cast<const CoupleDefinition *>(inputs.get());
                    TORCH_CHECK(couple,
                                "Unsupported constraint in INP export.");
                    const auto surface = this->_new_name("CouplingSurface");
                    assembly.m_content.emplace<Surface>(
                        surface, "NODE",
                        std::vector<SurfaceEntry>{{couple->m_instance_name + "." + couple->m_node_set_name, "1.", {}}});
                    assembly.m_content.emplace<Coupling>(name, couple->m_rp_name, surface);
                    assembly.m_content.emplace<Kinematic>(1, 3);
                }
                for (auto &link : links.m_records)
                {
                    assembly.m_content.m_records.push_back(std::move(link));
                }
                for (const auto &[name, inputs] : this->m_assembly_def.get_boundaries())
                {
                    if (const auto *boundary =
                            dynamic_cast<const BoundaryConditionDefinition *>(inputs.get()))
                    {
                        for (const auto component : boundary->m_components)
                        {
                            boundaries.push_back({boundary->m_instance_name + "." + boundary->m_node_set_name, component + 1,
                                                  component + 1, 0.});
                        }
                    }
                    else if (const auto *point =
                                 dynamic_cast<const BoundaryConditionRpDefinition *>(inputs.get()))
                    {
                        for (const auto component : point->m_components)
                        {
                            boundaries.push_back({point->m_rp_name, component + 1, component + 1, 0.});
                        }
                    }
                    else
                    {
                        TORCH_CHECK(false, "Unsupported boundary in INP export.");
                    }
                }
                if (!boundaries.empty())
                {
                    this->m_records.emplace<Boundary>(boundaries);
                }
            }

            /// Exports each static target with its continuation settings and absolute load targets.
            void _steps()
            {
                const auto &solver = this->m_controller.get_solver();
                auto names = solver.get_step_names();
                const bool has_steps = !names.empty();
                if (!has_steps)
                {
                    names.push_back("Static");
                }
                for (size_t index = 0; index < names.size(); ++index)
                {
                    const auto &name = names[index];
                    if (has_steps)
                    {
                        const auto parent = solver.get_parent(name);
                        TORCH_CHECK(index == 0 ? !parent
                                               : parent == std::optional<std::string>(names[index - 1]),
                                    "An Abaqus job requires a sequential work-condition chain.");
                    }
                    const auto &options = this->m_defaults;
                    auto &step =
                        this->m_records.emplace<Step>(name, this->m_nlgeom, this->m_maximum_increments);
                    step.m_content.emplace<Static>(options.m_initial_increment, 1.,
                                                   options.m_minimum_increment, options.m_maximum_increment);
                    std::map<std::pair<std::string, int64_t>, double> concentrated;
                    std::map<std::pair<std::string, std::string>, double> distributed;
                    std::map<std::string, double> pressures;
                    for (const auto &[load_name, definition] : this->m_assembly_def.get_loads())
                    {
                        const auto *inputs = &this->_target(load_name, name);
                        if (const auto *penalty = dynamic_cast<const PenaltyDofParameters *>(inputs);
                            this->m_penalties.contains(load_name))
                        {
                            TORCH_CHECK(penalty, "Expected penalty parameters for ", load_name);
                            concentrated[this->m_penalties.at(load_name)] +=
                                numeric(penalty->m_k).item<double>() * numeric(penalty->m_target).item<double>();
                            continue;
                        }
                        if (dynamic_cast<const PenaltyJointDefinition *>(definition.get()) ||
                            dynamic_cast<const SpringRpRpDefinition *>(definition.get()) ||
                            dynamic_cast<const SpringRpPointDefinition *>(definition.get()))
                        {
                            continue;
                        }
                        if (dynamic_cast<const ContactBaseDefinition *>(definition.get()))
                        {
                            TORCH_CHECK((dynamic_cast<const ContactDefinition *>(definition.get()) &&
                                         dynamic_cast<const ContactParameters *>(inputs)) ||
                                            (dynamic_cast<const ContactSelfDefinition *>(definition.get()) &&
                                             dynamic_cast<const ContactSelfParameters *>(inputs)),
                                        "Invalid contact inputs for ", load_name);
                            continue;
                        }
                        const auto *force = dynamic_cast<const ConcentrateForceDefinition *>(definition.get());
                        const auto *moment = dynamic_cast<const MomentDefinition *>(definition.get());
                        if (force || moment)
                        {
                            const auto &point = force ? force->m_rp_name : moment->m_rp_name;
                            const auto target = std::to_string(this->m_point_labels.at(point));
                            const auto &vector =
                                force ? dynamic_cast<const ConcentrateForceParameters &>(*inputs).m_force
                                      : dynamic_cast<const MomentParameters &>(*inputs).m_moment;
                            const auto values = numeric(vector).reshape({3});
                            for (int64_t axis = 0; axis < 3; ++axis)
                            {
                                concentrated[{target, axis + (force ? 1 : 4)}] += values[axis].item<double>();
                            }
                            continue;
                        }
                        if (const auto *body = dynamic_cast<const BodyForceDefinition *>(definition.get()))
                        {
                            const auto &instance = *this->m_assembly_def.get_instances().at(body->m_instance_name);
                            const auto &part = this->m_assembly.get_part(instance.m_part_name);
                            const auto &block = part.get_element(body->m_element_name).get_definition();
                            const auto &density = dynamic_cast<const BodyForceParameters &>(*inputs).m_force_density;
                            const auto values = numeric(density).reshape({3});
                            constexpr std::array kinds = {"BX", "BY", "BZ"};
                            const auto offset = this->m_offsets.at(instance.m_part_name).at(body->m_element_name);
                            for (size_t row = 0; row < block.m_elems.size(); ++row)
                            {
                                const auto target = body->m_instance_name + "." + std::to_string(offset + row);
                                for (int64_t axis = 0; axis < 3; ++axis)
                                {
                                    distributed[{target, kinds[axis]}] += values[axis].item<double>();
                                }
                            }
                            continue;
                        }
                        const auto *pressure = dynamic_cast<const PressureDefinition *>(definition.get());
                        TORCH_CHECK(pressure, "Unsupported load in INP export: ", load_name);
                        const auto *parameters = dynamic_cast<const PressureParameters *>(inputs);
                        TORCH_CHECK(parameters, "Pressure requires PressureParameters.");
                        const auto value = numeric(parameters->m_pressure);
                        TORCH_CHECK(value.numel() == 1, "INP pressure export requires a uniform scalar.");
                        const auto target = pressure->m_instance_name + "." + pressure->m_surface_name;
                        pressures.try_emplace(target, 0.).first->second += value.item<double>();
                    }
                    std::vector<NodalForce> nodal;
                    for (const auto &[key, value] : concentrated)
                    {
                        nodal.push_back({key.first, key.second, value});
                    }
                    if (!nodal.empty())
                    {
                        step.m_content.emplace<ConcentratedLoad>(std::move(nodal));
                    }
                    std::vector<DistributedForce> body;
                    for (const auto &[key, value] : distributed)
                    {
                        body.push_back({key.first, key.second, value});
                    }
                    if (!body.empty())
                    {
                        step.m_content.emplace<DistributedLoad>(std::move(body));
                    }
                    std::vector<DistributedForce> loads;
                    for (const auto &[target, pressure] : pressures)
                    {
                        loads.push_back({target, "P", pressure});
                    }
                    if (!loads.empty())
                    {
                        step.m_content.emplace<SurfaceLoad>(loads);
                    }
                    step.m_content.emplace<Output>();
                    step.m_content.emplace<NodeOutput>();
                }
            }
        };
    }  // namespace

    RecordList export_controller(const FEAController &p_controller,
                                 const bool p_nlgeom,
                                 const double p_initial_increment, const double p_minimum_increment,
                                 const double p_maximum_increment, const int64_t p_maximum_increments,
                                 const bool p_native_interactions)
    {
        TORCH_CHECK(typeid(p_controller.get_solver()) == typeid(StaticImplicitSolver),
                    "INP export supports static implicit analyses.");
        StaticOptions defaults;
        defaults.m_initial_increment = p_initial_increment;
        defaults.m_minimum_increment = p_minimum_increment;
        defaults.m_maximum_increment = p_maximum_increment;
        TORCH_CHECK(p_maximum_increments > 0, "maximum_increments must be positive.");
        const StaticImplicitSolver validation(defaults);
        const auto model = p_controller.has_assembly() ? nullptr : p_controller.get_definition().create_component();
        const auto &assembly = model ? dynamic_cast<const torchfea::Assembly &>(*model) : p_controller.get_assembly();
        return ControllerToInp(p_controller, assembly, p_nlgeom, defaults, p_maximum_increments,
                               p_native_interactions).build();
    }
}  // namespace torchfea::inp
