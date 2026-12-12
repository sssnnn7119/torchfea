#include "definition.h"

#include "archive.h"
#include "assembly/boundarys/boundary_condition_rp.h"
#include "assembly/constraints/couple.h"
#include "assembly/loads/pressure.h"
#include "part/elements/dimension3/c3d10.h"
#include "part/elements/dimension3/c3d15.h"
#include "part/elements/dimension3/c3d20.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/dimension3/c3d6.h"
#include "part/elements/dimension3/c3d8.h"
#include "part/elements/materials/linear_elastic.h"
#include "part/elements/materials/neo_hookean.h"

#include <algorithm>
#include <typeindex>
#include <utility>

namespace torchfea::archive
{
    namespace
    {
        // Stable tags belong to the archive. No compiler-generated type names are persisted.
        struct SolidType
        {
            std::string_view m_name;
            std::type_index m_type;
            std::shared_ptr<const ElementDefinition> (*m_create)(
                std::vector<int64_t>, std::vector<std::vector<int64_t>>, std::shared_ptr<const MaterialDefinition>);
        };

        template <class T>
        SolidType solid_type(const std::string_view p_name)
        {
            return {p_name, typeid(T),
                    [](std::vector<int64_t> p_labels, std::vector<std::vector<int64_t>> p_elems,
                       std::shared_ptr<const MaterialDefinition> p_material) -> std::shared_ptr<const ElementDefinition>
                    {
                        return std::make_shared<T>(std::move(p_labels), std::move(p_elems), std::move(p_material));
                    }};
        }

        const SolidType solids[] = {
            solid_type<C3D4Definition>("C3D4"), solid_type<C3D6Definition>("C3D6"),
            solid_type<C3D8Definition>("C3D8"), solid_type<C3D10Definition>("C3D10"),
            solid_type<C3D15Definition>("C3D15"), solid_type<C3D20Definition>("C3D20")};

        void write_named(Writer &p_out, const auto &p_objects, const auto &p_write)
        {
            p_out.integer(p_objects.size());
            for (const auto &[name, object] : p_objects)
            {
                TORCH_CHECK(object, "Missing definition: ", name);
                p_out.text(name);
                p_write(*object);
            }
        }

        void read_named(Reader &p_in, auto &p_objects, const auto &p_read)
        {
            for (auto n = p_in.count(); n; --n)
            {
                const auto name = p_in.text();
                TORCH_CHECK(p_objects.emplace(name, p_read()).second, "Duplicate archive key: ", name);
            }
        }

        void write_element(Writer &p_out, const ElementDefinition &p_element)
        {
            const auto type = std::find_if(std::begin(solids), std::end(solids), [&](const SolidType &p_type)
            {
                return p_type.m_type == typeid(p_element);
            });
            TORCH_CHECK(type != std::end(solids), "Unsupported element definition.");
            p_out.text(type->m_name);
            p_out.indices(p_element.m_element_labels);
            p_out.integer(p_element.m_elems.size());
            for (const auto &row : p_element.m_elems)
            {
                p_out.indices(row);
            }
            const auto *material = p_element.m_material_def.get();
            if (const auto *elastic = dynamic_cast<const LinearElasticDefinition *>(material))
            {
                p_out.text("LinearElastic");
                p_out.tensor(elastic->m_parameters.m_E);
                p_out.tensor(elastic->m_parameters.m_nu);
            }
            else if (const auto *neo = dynamic_cast<const NeoHookeanDefinition *>(material))
            {
                p_out.text("NeoHookean");
                p_out.tensor(neo->m_parameters.m_mu);
                p_out.tensor(neo->m_parameters.m_kappa);
            }
            else
            {
                TORCH_CHECK(false, "Missing or unsupported material definition.");
            }
        }

        std::shared_ptr<const ElementDefinition> read_element(Reader &p_in)
        {
            const auto name = p_in.text();
            const auto type = std::find_if(std::begin(solids), std::end(solids), [&](const SolidType &p_type)
            {
                return p_type.m_name == name;
            });
            TORCH_CHECK(type != std::end(solids), "Unknown element definition: ", name);
            auto labels = p_in.indices();
            const auto count = p_in.count();
            TORCH_CHECK(count == labels.size(), "Element labels and connectivity have different sizes.");
            std::vector<std::vector<int64_t>> elems;
            elems.reserve(count);
            for (size_t i = 0; i < count; ++i)
            {
                elems.push_back(p_in.indices());
            }

            const auto tag = p_in.text();
            std::shared_ptr<const MaterialDefinition> material;
            if (tag == "LinearElastic")
            {
                material = std::make_shared<LinearElasticDefinition>(
                    LinearElasticParameters{p_in.tensor(), p_in.tensor()});
            }
            else if (tag == "NeoHookean")
            {
                material = std::make_shared<NeoHookeanDefinition>(
                    NeoHookeanParameters{p_in.tensor(), p_in.tensor()});
            }
            else
            {
                TORCH_CHECK(false, "Unknown material definition: ", tag);
            }
            return type->m_create(std::move(labels), std::move(elems), std::move(material));
        }

        void write_part(Writer &p_out, const PartDefinition &p_part)
        {
            p_out.tensor(p_part.m_parameters.m_nodes);
            p_out.integer(p_part.m_order);
            write_named(p_out, p_part.m_elements_def, [&](const ElementDefinition &p_element)
            {
                write_element(p_out, p_element);
            });
            for (const auto *sets : {&p_part.m_node_sets, &p_part.m_element_sets})
            {
                p_out.integer(sets->size());
                for (const auto &[name, members] : *sets)
                {
                    p_out.text(name);
                    p_out.indices(members);
                }
            }
            p_out.integer(p_part.m_surfaces.size());
            for (const auto &[name, groups] : p_part.m_surfaces)
            {
                p_out.text(name);
                p_out.integer(groups.size());
                for (const auto &[labels, face] : groups)
                {
                    p_out.indices(labels);
                    p_out.integer(face);
                }
            }
        }

        std::shared_ptr<PartDefinition> read_part(Reader &p_in)
        {
            const auto nodes = p_in.tensor();
            const auto order = p_in.integer();
            TORCH_CHECK(order >= 0 && order <= UINT8_MAX, "Invalid part order.");
            auto part = std::make_shared<PartDefinition>(PartParameters(nodes), static_cast<uint8_t>(order));
            read_named(p_in, part->m_elements_def, [&] { return read_element(p_in); });
            read_named(p_in, part->m_node_sets, [&] { return p_in.indices(); });
            read_named(p_in, part->m_element_sets, [&] { return p_in.indices(); });
            read_named(p_in, part->m_surfaces, [&]
            {
                std::vector<std::pair<std::vector<int64_t>, int64_t>> groups;
                for (auto n = p_in.count(); n; --n)
                {
                    auto labels = p_in.indices();
                    groups.emplace_back(std::move(labels), p_in.integer());
                }
                return groups;
            });
            return part;
        }
    }  // namespace

    std::string write_definition(const AssemblyDefinition &p_definition)
    {
        Writer out;
        write_named(out, p_definition.m_parts_def, [&](const PartDefinition &p_part)
        {
            write_part(out, p_part);
        });
        write_named(out, p_definition.m_instances_def, [&](const InstanceDefinition &p_instance)
        {
            out.text(p_instance.m_part_name);
            out.tensor(p_instance.m_parameters.m_translation);
            out.tensor(p_instance.m_parameters.m_rotation);
        });
        write_named(out, p_definition.m_reference_points_def, [&](const ReferencePointDefinition &p_point)
        {
            out.tensor(p_point.m_parameters.m_node);
        });
        write_named(out, p_definition.m_loads_def, [&](const LoadDefinition &p_load)
        {
            const auto *pressure = dynamic_cast<const PressureDefinition *>(&p_load);
            TORCH_CHECK(pressure, "Unsupported load definition.");
            out.text("Pressure");
            out.text(pressure->m_instance_name);
            out.text(pressure->m_surface_name);
        });
        write_named(out, p_definition.m_constraints_def, [&](const ConstraintDefinition &p_constraint)
        {
            const auto *couple = dynamic_cast<const CoupleDefinition *>(&p_constraint);
            TORCH_CHECK(couple, "Unsupported constraint definition.");
            out.text("Couple");
            out.text(couple->m_instance);
            out.text(couple->m_set);
            out.text(couple->m_rp);
        });
        write_named(out, p_definition.m_boundaries_def, [&](const BoundaryDefinition &p_boundary)
        {
            if (const auto *bc = dynamic_cast<const BoundaryConditionDefinition *>(&p_boundary))
            {
                out.text("BoundaryCondition");
                out.text(bc->m_instance);
                out.text(bc->m_set);
                out.indices(bc->m_components);
            }
            else if (const auto *rp = dynamic_cast<const BoundaryConditionRpDefinition *>(&p_boundary))
            {
                out.text("BoundaryConditionRp");
                out.text(rp->m_rp);
                out.indices(rp->m_components);
            }
            else
            {
                TORCH_CHECK(false, "Unsupported boundary definition.");
            }
        });
        return std::move(out.m_data);
    }

    AssemblyDefinition read_definition(const std::string_view p_data)
    {
        Reader in(p_data);
        AssemblyDefinition definition;
        read_named(in, definition.m_parts_def, [&] { return read_part(in); });
        read_named(in, definition.m_instances_def, [&]
        {
            const auto part = in.text();
            return std::make_shared<InstanceDefinition>(part, InstanceParameters{in.tensor(), in.tensor()});
        });
        read_named(in, definition.m_reference_points_def, [&]
        {
            return std::make_shared<ReferencePointDefinition>(ReferencePointParameters(in.tensor()));
        });
        read_named(in, definition.m_loads_def, [&]
        {
            TORCH_CHECK(in.text() == "Pressure", "Unknown load definition.");
            const auto instance = in.text();
            return std::make_shared<PressureDefinition>(instance, in.text());
        });
        read_named(in, definition.m_constraints_def, [&]
        {
            TORCH_CHECK(in.text() == "Couple", "Unknown constraint definition.");
            const auto instance = in.text();
            const auto set = in.text();
            return std::make_shared<CoupleDefinition>(instance, set, in.text());
        });
        read_named(in, definition.m_boundaries_def, [&]() -> std::shared_ptr<const BoundaryDefinition>
        {
            const auto tag = in.text();
            const auto target = in.text();
            if (tag == "BoundaryCondition")
            {
                const auto set = in.text();
                return std::make_shared<BoundaryConditionDefinition>(target, set, in.indices());
            }
            TORCH_CHECK(tag == "BoundaryConditionRp", "Unknown boundary definition: ", tag);
            return std::make_shared<BoundaryConditionRpDefinition>(target, in.indices());
        });
        in.finish();
        return definition;
    }
}  // namespace torchfea::archive
