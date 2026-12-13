#include "serialization/definition.h"

#include "assembly/boundarys/boundary_condition_rp.h"
#include "assembly/constraints/couple.h"
#include "part/elements/dimension3/c3d10.h"
#include "part/elements/dimension3/c3d15.h"
#include "part/elements/dimension3/c3d20.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/dimension3/c3d6.h"
#include "part/elements/dimension3/c3d8.h"
#include "part/elements/materials/arruda_boyce.h"
#include "part/elements/materials/gent.h"
#include "part/elements/materials/linear_elastic.h"
#include "part/elements/materials/mooney_rivlin.h"
#include "part/elements/materials/neo_hookean.h"
#include "part/elements/materials/neo_hookean_lnj.h"
#include "part/elements/materials/ogden.h"
#include "part/elements/materials/yeoh.h"
#include "serialization/archive.h"
#include "serialization/load.h"

#include <algorithm>
#include <set>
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
            std::shared_ptr<ElementDefinition> (*m_create)(std::vector<std::vector<int64_t>>);
        };

        template <class T>
        SolidType solid_type(const std::string_view p_name)
        {
            return {p_name, typeid(T),
                    [](std::vector<std::vector<int64_t>> p_elems) -> std::shared_ptr<ElementDefinition>
                    {
                        return std::make_shared<T>(std::move(p_elems));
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

        /// Reads complete children through the owning definition's named setter.
        void read_children(Reader &p_in, auto &p_parent, const auto p_set, const auto &p_read)
        {
            std::set<std::string> names;
            for (auto n = p_in.count(); n; --n)
            {
                const auto name = p_in.text();
                TORCH_CHECK(names.insert(name).second, "Duplicate archive key: ", name);
                (p_parent.*p_set)(p_read(), name);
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
            p_out.integer(p_element.m_elems.size());
            for (const auto &row : p_element.m_elems)
            {
                p_out.indices(row);
            }
            write_named(p_out, p_element.get_materials(), [&](const MaterialDefinition &p_material)
            {
                if (const auto *elastic = dynamic_cast<const LinearElasticDefinition *>(&p_material))
                {
                    p_out.text("LinearElastic");
                    p_out.tensor(elastic->m_parameters.m_E);
                    p_out.tensor(elastic->m_parameters.m_nu);
                }
                else if (const auto *neo = dynamic_cast<const NeoHookeanDefinition *>(&p_material))
                {
                    p_out.text("NeoHookean");
                    p_out.tensor(neo->m_parameters.m_mu);
                    p_out.tensor(neo->m_parameters.m_kappa);
                }
                else if (const auto *material = dynamic_cast<const NeoHookeanLnJDefinition *>(&p_material))
                {
                    p_out.text("NeoHookeanLnJ");
                    p_out.tensor(material->m_parameters.m_mu);
                    p_out.tensor(material->m_parameters.m_kappa);
                }
                else if (const auto *material = dynamic_cast<const MooneyRivlinDefinition *>(&p_material))
                {
                    p_out.text("MooneyRivlin");
                    p_out.tensor(material->m_parameters.m_c10);
                    p_out.tensor(material->m_parameters.m_c01);
                    p_out.tensor(material->m_parameters.m_kappa);
                }
                else if (const auto *material = dynamic_cast<const YeohDefinition *>(&p_material))
                {
                    p_out.text("Yeoh");
                    p_out.tensor(material->m_parameters.m_c1);
                    p_out.tensor(material->m_parameters.m_c2);
                    p_out.tensor(material->m_parameters.m_c3);
                    p_out.tensor(material->m_parameters.m_kappa);
                }
                else if (const auto *material = dynamic_cast<const GentDefinition *>(&p_material))
                {
                    p_out.text("Gent");
                    p_out.tensor(material->m_parameters.m_mu);
                    p_out.tensor(material->m_parameters.m_Jm);
                    p_out.tensor(material->m_parameters.m_kappa);
                }
                else if (const auto *material = dynamic_cast<const ArrudaBoyceDefinition *>(&p_material))
                {
                    p_out.text(material->m_abaqus_volume ? "ArrudaBoyceAbaqus" : "ArrudaBoyce");
                    p_out.tensor(material->m_parameters.m_mu);
                    p_out.tensor(material->m_parameters.m_N);
                    p_out.tensor(material->m_parameters.m_kappa);
                }
                else if (const auto *material = dynamic_cast<const OgdenDefinition *>(&p_material))
                {
                    p_out.text("Ogden");
                    p_out.tensor(material->m_parameters.m_mu);
                    p_out.tensor(material->m_parameters.m_alpha);
                    p_out.tensor(material->m_parameters.m_kappa);
                }
                else
                {
                    TORCH_CHECK(false, "Missing or unsupported material definition.");
                }
            });
            p_out.integer(p_element.get_material_element_indices().size());
            for (const auto &[name, rows] : p_element.get_material_element_indices())
            {
                p_out.text(name);
                p_out.indices(rows);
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
            const auto count = p_in.count();
            std::vector<std::vector<int64_t>> elems;
            elems.reserve(count);
            for (size_t i = 0; i < count; ++i)
            {
                elems.push_back(p_in.indices());
            }

            auto block = type->m_create(std::move(elems));
            std::map<std::string, std::shared_ptr<const MaterialDefinition>> materials;
            std::map<std::string, std::vector<int64_t>> regions;
            read_named(p_in, materials, [&]
            {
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
                else if (tag == "NeoHookeanLnJ")
                {
                    material = std::make_shared<NeoHookeanLnJDefinition>(
                        NeoHookeanLnJParameters{p_in.tensor(), p_in.tensor()});
                }
                else if (tag == "MooneyRivlin")
                {
                    material = std::make_shared<MooneyRivlinDefinition>(
                        MooneyRivlinParameters{p_in.tensor(), p_in.tensor(), p_in.tensor()});
                }
                else if (tag == "Yeoh")
                {
                    material = std::make_shared<YeohDefinition>(
                        YeohParameters{p_in.tensor(), p_in.tensor(), p_in.tensor(), p_in.tensor()});
                }
                else if (tag == "Gent")
                {
                    material = std::make_shared<GentDefinition>(
                        GentParameters{p_in.tensor(), p_in.tensor(), p_in.tensor()});
                }
                else if (tag == "ArrudaBoyce" || tag == "ArrudaBoyceAbaqus")
                {
                    material = std::make_shared<ArrudaBoyceDefinition>(
                        ArrudaBoyceParameters{p_in.tensor(), p_in.tensor(), p_in.tensor()}, tag == "ArrudaBoyceAbaqus");
                }
                else if (tag == "Ogden")
                {
                    material = std::make_shared<OgdenDefinition>(
                        OgdenParameters{p_in.tensor(), p_in.tensor(), p_in.tensor()});
                }
                else
                {
                    TORCH_CHECK(false, "Unknown material definition: ", tag);
                }
                return material;
            });
            read_named(p_in, regions, [&] { return p_in.indices(); });
            for (auto &[key, material] : materials)
            {
                TORCH_CHECK(!key.empty(), "Empty material name in archive.");
                auto region = regions.extract(key);
                if (region.empty())
                {
                    block->add_material(std::move(material), key);
                }
                else
                {
                    block->add_material(std::move(material), key, std::move(region.mapped()));
                }
            }
            TORCH_CHECK(regions.empty(), "Unknown material in archived selection.");
            return block;
        }

        void write_part(Writer &p_out, const PartDefinition &p_part)
        {
            p_out.tensor(p_part.m_parameters.m_nodes);
            p_out.integer(p_part.m_order);
            for (const auto &[name, block] : p_part.get_elements())
            {
                const auto *solid = dynamic_cast<const Element3DDefinition *>(block.get());
                TORCH_CHECK(!solid || solid->get_energies().empty(),
                            "TFEA cannot represent element energies on block: ", name);
            }
            write_named(p_out, p_part.get_elements(), [&](const ElementDefinition &p_element)
            {
                write_element(p_out, p_element);
            });
            p_out.integer(p_part.get_node_sets().size());
            for (const auto &[name, members] : p_part.get_node_sets())
            {
                p_out.text(name);
                p_out.indices(members);
            }
            write_named(p_out, p_part.get_surfaces(), [&](const SurfaceDefinition &p_surface)
            {
                p_out.integer(p_surface.m_groups.size());
                for (const auto &[block, rows, face] : p_surface.m_groups)
                {
                    p_out.text(block);
                    p_out.indices(rows);
                    p_out.integer(face);
                }
            });
        }

        std::shared_ptr<PartDefinition> read_part(Reader &p_in)
        {
            const auto nodes = p_in.tensor();
            const auto order = p_in.integer();
            TORCH_CHECK(order >= 0 && order <= UINT8_MAX, "Invalid part order.");
            auto part = std::make_shared<PartDefinition>(PartParameters(nodes), static_cast<uint8_t>(order));
            read_children(p_in, *part, &PartDefinition::set_element, [&] { return read_element(p_in); });
            read_children(p_in, *part, &PartDefinition::set_node_set, [&] { return p_in.indices(); });
            read_children(p_in, *part, &PartDefinition::set_surface, [&]
            {
                auto surface = std::make_shared<SurfaceDefinition>();
                for (auto n = p_in.count(); n; --n)
                {
                    surface->m_groups.push_back({p_in.text(), p_in.indices(), p_in.integer()});
                }
                return surface;
            });
            return part;
        }
    }  // namespace

    std::string write_definition(const AssemblyDefinition &p_definition)
    {
        Writer out;
        write_named(out, p_definition.get_parts(), [&](const PartDefinition &p_part)
        {
            write_part(out, p_part);
        });
        write_named(out, p_definition.get_instances(), [&](const InstanceDefinition &p_instance)
        {
            out.text(p_instance.m_part_name);
            out.tensor(p_instance.m_parameters.m_translation);
            out.tensor(p_instance.m_parameters.m_rotation);
        });
        write_named(out, p_definition.get_reference_points(), [&](const ReferencePointDefinition &p_point)
        {
            out.tensor(p_point.m_parameters.m_node);
        });
        write_named(out, p_definition.get_loads(), [&](const LoadDefinition &p_load)
        {
            write_load(out, p_load);
        });
        write_named(out, p_definition.get_constraints(), [&](const ConstraintDefinition &p_constraint)
        {
            const auto *couple = dynamic_cast<const CoupleDefinition *>(&p_constraint);
            TORCH_CHECK(couple, "Unsupported constraint definition.");
            out.text("Couple");
            out.text(couple->m_instance_name);
            out.text(couple->m_node_set_name);
            out.text(couple->m_rp_name);
        });
        write_named(out, p_definition.get_boundaries(), [&](const BoundaryDefinition &p_boundary)
        {
            if (const auto *bc = dynamic_cast<const BoundaryConditionDefinition *>(&p_boundary))
            {
                out.text("BoundaryCondition");
                out.text(bc->m_instance_name);
                out.text(bc->m_node_set_name);
                out.indices(bc->m_components);
            }
            else if (const auto *rp = dynamic_cast<const BoundaryConditionRpDefinition *>(&p_boundary))
            {
                out.text("BoundaryConditionRp");
                out.text(rp->m_rp_name);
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
        read_children(in, definition, &AssemblyDefinition::set_part, [&] { return read_part(in); });
        read_children(in, definition, &AssemblyDefinition::set_instance, [&]
        {
            const auto part = in.text();
            return std::make_shared<InstanceDefinition>(part, InstanceParameters{in.tensor(), in.tensor()});
        });
        read_children(in, definition, &AssemblyDefinition::set_reference_point, [&]
        {
            return std::make_shared<ReferencePointDefinition>(ReferencePointParameters(in.tensor()));
        });
        read_children(in, definition, &AssemblyDefinition::set_load, [&] { return read_load(in); });
        read_children(in, definition, &AssemblyDefinition::set_constraint, [&]
        {
            TORCH_CHECK(in.text() == "Couple", "Unknown constraint definition.");
            const auto instance = in.text();
            const auto set = in.text();
            return std::make_shared<CoupleDefinition>(instance, set, in.text());
        });
        read_children(in, definition, &AssemblyDefinition::set_boundary, [&]() -> std::shared_ptr<const BoundaryDefinition>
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
