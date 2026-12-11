#include "inp/export.h"

#include "assembly/boundarys/boundary_condition_rp.h"
#include "assembly/constraints/couple.h"
#include "assembly/loads/pressure.h"
#include "inp/parse.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/dimension3/c3d6.h"
#include "part/elements/dimension3/c3d8.h"
#include "part/elements/dimension3/c3d10.h"
#include "part/elements/dimension3/c3d15.h"
#include "part/elements/dimension3/c3d20.h"
#include "part/elements/materials/linear_elastic.h"
#include "part/elements/materials/neo_hookean.h"
#include "utils/rotation.h"

#include <array>
#include <cmath>
#include <map>
#include <numbers>
#include <limits>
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
        std::string element_type(const std::shared_ptr<BaseElement> &p_element)
        {
            if (std::dynamic_pointer_cast<const C3D4>(p_element))
            {
                return "C3D4";
            }
            if (std::dynamic_pointer_cast<const C3D6>(p_element))
            {
                return "C3D6";
            }
            if (std::dynamic_pointer_cast<const C3D8>(p_element))
            {
                return "C3D8";
            }
            if (std::dynamic_pointer_cast<const C3D10>(p_element))
            {
                return "C3D10";
            }
            if (std::dynamic_pointer_cast<const C3D15>(p_element))
            {
                return "C3D15";
            }
            if (std::dynamic_pointer_cast<const C3D20>(p_element))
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
            const auto values = torch::broadcast_to(numeric(p_value), {p_count, p_quadrature});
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
            /// @param[in] p_nlgeom Geometric nonlinearity flag for exported steps.
            /// @param[in] p_defaults Exported continuation settings.
            /// @param[in] p_maximum_increments Accepted increment limit for exported steps.
            ControllerToInp(const FEAController &p_controller, const bool p_nlgeom,
                            const StaticOptions p_defaults, const int64_t p_maximum_increments)
                : m_controller(p_controller), m_definition(p_controller.get_assembly().get_definition()),
                  m_nlgeom(p_nlgeom), m_maximum_increments(p_maximum_increments), m_defaults(p_defaults)
            {
            }

            /// Converts the undeformed parts, assembly conditions and ordered work conditions.
            ///
            /// @param[in] p_parts Registered source meshes, extended locally for unnamed placements.
            /// @return Owned Abaqus job records.
            RecordList build(std::map<std::string, std::shared_ptr<torchfea::Part>> p_parts)
            {
                for (const auto &[name, part] : p_parts)
                {
                    this->m_part_names.try_emplace(part.get(), name);
                }
                for (const auto &[name, inputs] : this->m_definition.m_instances)
                {
                    const auto &part = inputs.first->m_part;
                    if (!this->m_part_names.contains(part.get()))
                    {
                        auto part_name = this->_new_name("Part");
                        while (p_parts.contains(part_name))
                        {
                            part_name = this->_new_name("Part");
                        }
                        p_parts.emplace(part_name, part);
                        this->m_part_names.emplace(part.get(), part_name);
                    }
                }
                this->m_records = text::parse("*Heading\nTorchFEA static analysis\n"
                                              "** Coordinates and constants use the model's original units.\n"
                                              "*Preprint,echo=NO,model=NO,history=NO,contact=NO\n");
                for (const auto &[name, part] : p_parts)
                {
                    this->_part(name, *part);
                }
                for (auto &material : this->m_materials)
                {
                    this->m_records.m_records.push_back(std::move(material));
                }
                this->_assembly();
                this->_steps();
                return std::move(this->m_records);
            }

        private:
            const FEAController &m_controller;       ///< Borrowed native model and static solver.
            const AssemblyDefinition &m_definition;  ///< Borrowed assembly inputs.
            const bool m_nlgeom;                     ///< Exported geometric nonlinearity flag.
            const int64_t m_maximum_increments;      ///< Exported accepted increment limit.
            const StaticOptions m_defaults;          ///< Explicit fallback continuation controls.
            RecordList m_records;                    ///< Owned document under construction.
            int64_t m_name_count = 0;  ///< Counter for generated material, section and coupling names.
            std::map<const torchfea::Part *, std::string> m_part_names;  ///< Names of shared source meshes.
            std::map<std::tuple<std::string, double, double>, std::string>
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
            /// @param[in] p_first Young's modulus or shear modulus.
            /// @param[in] p_second Poisson ratio or bulk modulus.
            /// @return Material name referenced by a solid section.
            std::string _material(const std::string &p_type, const double p_first, const double p_second)
            {
                const auto key = std::tuple{p_type, p_first, p_second};
                if (const auto found = this->m_material_names.find(key);
                    found != this->m_material_names.end())
                {
                    return found->second;
                }
                const auto name = this->_new_name("Material");
                auto material = std::make_unique<Material>(name);
                if (p_type == "Elastic")
                {
                    material->m_content.emplace<Elastic>(p_first, p_second);
                }
                else
                {
                    TORCH_CHECK(p_first > 0 && p_second > 0,
                                "Neo-Hookean moduli must be positive for INP export.");
                    material->m_content.emplace<Hyperelastic>("NEO HOOKE", 1,
                                                              std::vector<double>{p_first / 2, 2 / p_second});
                }
                this->m_material_names.emplace(key, name);
                this->m_materials.push_back(std::move(material));
                return name;
            }

            /// Exports a shared reference part, retaining labels, named sets and Abaqus face numbers.
            ///
            /// @param[in] p_name Part registry name.
            /// @param[in] p_part Source model whose inputs are exported.
            void _part(const std::string &p_name, const torchfea::Part &p_part)
            {
                auto &part = this->m_records.emplace<Part>(p_name);
                const auto nodes = numeric(p_part.get_nodes());
                const auto &definition = p_part.get_definition();
                part.m_content.emplace<Nodes>(torch::arange(1, nodes.size(0) + 1, torch::kLong), nodes);
                for (const auto &[name, rows] : definition.m_node_sets)
                {
                    this->m_generated_names.insert(name);
                    part.m_content.emplace<NodeSet>(name, set_members(rows));
                }
                for (const auto &[name, members] : definition.m_element_sets)
                {
                    this->m_generated_names.insert(name);
                    part.m_content.emplace<ElementSet>(name, set_members(members));
                }
                for (const auto &[name, element] : definition.m_elements)
                {
                    const auto solid = std::dynamic_pointer_cast<const Element3D>(element);
                    TORCH_CHECK(solid, "Missing supported solid element: ", name);
                    const auto &inputs = solid->get_definition();
                    TORCH_CHECK(inputs.m_material, "Missing supported solid material.");
                    std::vector<int64_t> connectivity;
                    for (const auto &row : inputs.m_elems)
                    {
                        for (const auto node : row)
                        {
                            TORCH_CHECK(node >= 0 && node < nodes.size(0), "Invalid solid node index.");
                            connectivity.push_back(node + 1);
                        }
                    }
                    std::vector<int64_t> element_labels;
                    for (const auto label : inputs.m_element_labels)
                    {
                        TORCH_CHECK(label >= 0 && label < std::numeric_limits<int64_t>::max(),
                                    "Invalid element label.");
                        element_labels.push_back(label + 1);
                    }
                    const auto count = static_cast<int64_t>(element_labels.size());
                    const auto width =
                        inputs.m_elems.empty() ? 0 : static_cast<int64_t>(inputs.m_elems.front().size());
                    if (!count)
                    {
                        continue;
                    }
                    part.m_content.emplace<Elements>(
                        element_type(element), torch::tensor(element_labels, torch::kLong),
                        torch::tensor(connectivity, torch::kLong).reshape({count, width}));
                    const auto quadrature = solid->quadrature().m_weights.numel();
                    std::string type;
                    torch::Tensor first;
                    torch::Tensor second;
                    if (const auto elastic = std::dynamic_pointer_cast<const LinearElastic>(inputs.m_material))
                    {
                        const auto parameters = elastic->get_parameters();
                        type = "Elastic";
                        first = element_field(parameters.m_E, count, quadrature);
                        second = element_field(parameters.m_nu, count, quadrature);
                    }
                    else if (const auto neo = std::dynamic_pointer_cast<const NeoHookean>(inputs.m_material))
                    {
                        const auto parameters = neo->get_parameters();
                        type = "NeoHookean";
                        first = element_field(parameters.m_mu, count, quadrature);
                        second = element_field(parameters.m_kappa, count, quadrature);
                    }
                    else
                    {
                        TORCH_CHECK(false, "Unsupported material in INP export.");
                    }
                    std::map<std::pair<double, double>, std::vector<std::string>> regions;
                    for (int64_t row = 0; row < count; ++row)
                    {
                        regions.try_emplace({first[row].item<double>(), second[row].item<double>()})
                            .first->second.push_back(std::to_string(element_labels[row]));
                    }
                    for (const auto &[constants, members] : regions)
                    {
                        const auto set = this->_new_name("Section");
                        part.m_content.emplace<ElementSet>(set, members);
                        part.m_content.emplace<SolidSection>(
                            set, this->_material(type, constants.first, constants.second));
                    }
                }
                for (const auto &[name, groups] : definition.m_surfaces)
                {
                    std::vector<SurfaceEntry> entries;
                    for (const auto &[members, face] : groups)
                    {
                        for (const auto &label : set_members(members))
                        {
                            entries.push_back({label, "S" + std::to_string(face + 1), {}});
                        }
                    }
                    part.m_content.emplace<Surface>(name, "ELEMENT", entries);
                }
            }

            /// Exports placed instances, reference nodes, rigid couplings and fixed zero boundaries.
            void _assembly()
            {
                auto &assembly = this->m_records.emplace<Assembly>("Assembly");
                for (const auto &[name, inputs] : this->m_definition.m_instances)
                {
                    const auto parameters = this->m_controller.get_assembly().get_instance(name).get_parameters();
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
                                                         this->m_part_names.at(inputs.first->m_part.get()),
                                                         vector_values(matrix.t().matmul(translation)), axis);
                }
                std::vector<torch::Tensor> coordinates;
                for (const auto &[name, inputs] : this->m_definition.m_reference_points)
                {
                    const auto label = static_cast<int64_t>(coordinates.size()) + 1;
                    this->m_point_labels.emplace(name, label);
                    coordinates.push_back(numeric(this->m_controller.get_assembly().get_reference_point(name).get_parameters().m_node).reshape({3}));
                }
                if (!coordinates.empty())
                {
                    assembly.m_content.emplace<Nodes>(torch::arange(1, coordinates.size() + 1, torch::kLong),
                                                      torch::stack(coordinates));
                }
                for (const auto &[name, label] : this->m_point_labels)
                {
                    assembly.m_content.emplace<NodeSet>(name,
                                                        std::vector<std::string>{std::to_string(label)});
                }
                for (const auto &[name, inputs] : this->m_definition.m_constraints)
                {
                    const auto *couple = dynamic_cast<const CoupleDefinition *>(inputs.first.get());
                    TORCH_CHECK(couple && dynamic_cast<const EmptyParameters *>(inputs.second.get()),
                                "Unsupported constraint in INP export.");
                    const auto surface = this->_new_name("CouplingSurface");
                    assembly.m_content.emplace<Surface>(
                        surface, "NODE",
                        std::vector<SurfaceEntry>{{couple->m_instance + "." + couple->m_set, "1.", {}}});
                    assembly.m_content.emplace<Coupling>(name, couple->m_rp, surface);
                    assembly.m_content.emplace<Kinematic>(1, 3);
                }
                std::vector<BoundaryValue> boundaries;
                for (const auto &[name, inputs] : this->m_definition.m_boundaries)
                {
                    TORCH_CHECK(dynamic_cast<const EmptyParameters *>(inputs.second.get()),
                                "Unsupported boundary parameters.");
                    if (const auto *boundary =
                            dynamic_cast<const BoundaryConditionDefinition *>(inputs.first.get()))
                    {
                        for (const auto component : boundary->m_components)
                        {
                            boundaries.push_back({boundary->m_instance + "." + boundary->m_set, component + 1,
                                                  component + 1, 0.});
                        }
                    }
                    else if (const auto *point =
                                 dynamic_cast<const BoundaryConditionRpDefinition *>(inputs.first.get()))
                    {
                        for (const auto component : point->m_components)
                        {
                            boundaries.push_back({point->m_rp, component + 1, component + 1, 0.});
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

            /// Exports each static target with its continuation settings and absolute pressures.
            void _steps()
            {
                const auto &solver = this->m_controller.get_solver();
                auto names = solver.get_step_names();
                if (names.empty())
                {
                    TORCH_CHECK(this->m_definition.m_loads.empty(),
                                "Define work conditions before exporting loaded analysis.");
                    names.push_back("Static");
                }
                for (size_t index = 0; index < names.size(); ++index)
                {
                    const auto &name = names[index];
                    const auto has_steps = !solver.get_step_names().empty();
                    const auto *condition = has_steps ? &solver.get_step(name) : nullptr;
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
                    std::map<std::string, double> pressures;
                    for (const auto &[load_name, definition] : this->m_definition.m_loads)
                    {
                        const auto *pressure = dynamic_cast<const PressureDefinition *>(definition.get());
                        TORCH_CHECK(pressure && condition, "Unsupported load in INP export.");
                        const auto *parameters = dynamic_cast<const PressureParameters *>(
                            condition->m_load_parameters.at(load_name).get());
                        TORCH_CHECK(parameters, "Pressure requires PressureParameters.");
                        const auto value = numeric(parameters->m_pressure);
                        TORCH_CHECK(value.numel() == 1, "INP pressure export requires a uniform scalar.");
                        const auto target = pressure->m_instance_name + "." + pressure->m_surface_name;
                        pressures.try_emplace(target, 0.).first->second += value.item<double>();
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
                                 const std::map<std::string, std::shared_ptr<torchfea::Part>> &p_parts, const bool p_nlgeom,
                                 const double p_initial_increment, const double p_minimum_increment,
                                 const double p_maximum_increment, const int64_t p_maximum_increments,
                                 const bool p_native_interactions)
    {
        (void)p_native_interactions;
        TORCH_CHECK(typeid(p_controller.get_solver()) == typeid(StaticImplicitSolver),
                    "INP export supports static implicit analyses.");
        StaticOptions defaults;
        defaults.m_initial_increment = p_initial_increment;
        defaults.m_minimum_increment = p_minimum_increment;
        defaults.m_maximum_increment = p_maximum_increment;
        TORCH_CHECK(p_maximum_increments > 0, "maximum_increments must be positive.");
        const StaticImplicitSolver validation(defaults);
        return ControllerToInp(p_controller, p_nlgeom, defaults, p_maximum_increments).build(p_parts);
    }
}  // namespace torchfea::inp
