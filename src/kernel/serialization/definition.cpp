#include "serialization/definition.h"

#include "assembly/assembly.h"
#include "assembly/boundarys/boundary_condition_rp.h"
#include "assembly/constraints/couple.h"
#include "assembly/loads/body_force.h"
#include "assembly/loads/concentrate_force.h"
#include "assembly/loads/contact.h"
#include "assembly/loads/contact_self.h"
#include "assembly/loads/moment.h"
#include "assembly/loads/penalty_dof.h"
#include "assembly/loads/pressure.h"
#include "assembly/loads/single_dof_joint.h"
#include "assembly/loads/spherical_joint.h"
#include "assembly/loads/spring_rp_point.h"
#include "assembly/loads/spring_rp_rp.h"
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

namespace torchfea::archive
{
    namespace
    {
        template <class T> std::shared_ptr<const ElementDefinition> read_solid(Reader &p_in)
        {
            auto block = std::make_shared<T>(std::vector<std::vector<int64_t>>{});
            block->deserialize(p_in);
            return block;
        }
    } // namespace

    Registry::Registry()
    {
        this->m_elements.add<C3D4Definition>("C3D4", read_solid<C3D4Definition>);
        this->m_elements.add<C3D6Definition>("C3D6", read_solid<C3D6Definition>);
        this->m_elements.add<C3D8Definition>("C3D8", read_solid<C3D8Definition>);
        this->m_elements.add<C3D10Definition>("C3D10", read_solid<C3D10Definition>);
        this->m_elements.add<C3D15Definition>("C3D15", read_solid<C3D15Definition>);
        this->m_elements.add<C3D20Definition>("C3D20", read_solid<C3D20Definition>);

        this->m_materials.add<LinearElasticDefinition>("LinearElastic");
        this->m_materials.add<NeoHookeanDefinition>("NeoHookean");
        this->m_materials.add<NeoHookeanLnJDefinition>("NeoHookeanLnJ");
        this->m_materials.add<MooneyRivlinDefinition>("MooneyRivlin");
        this->m_materials.add<YeohDefinition>("Yeoh");
        this->m_materials.add<GentDefinition>("Gent");
        this->m_materials.add<ArrudaBoyceDefinition>("ArrudaBoyce");
        this->m_materials.add<OgdenDefinition>("Ogden");

        this->m_constraints.add<CoupleDefinition>("Couple");
        this->m_boundaries.add<BoundaryConditionDefinition>("BoundaryCondition");
        this->m_boundaries.add<BoundaryConditionRpDefinition>("BoundaryConditionRp");

        this->add_load<ConcentrateForce>("ConcentrateForce", 3);
        this->add_load<Moment>("Moment", 3);
        this->add_load<BodyForce>("BodyForce", 3);
        this->add_load<PenaltyDof>("PenaltyDof", 2);
        this->add_load<SpringRpRp>("SpringRpRp", 1, true);
        this->add_load<SpringRpPoint>("SpringRpPoint", 4, true);
        this->add_load<SphericalJoint>("SphericalJoint", 4);
        this->add_load<SingleDoFJoint>("SingleDoFJoint", 10);
        this->add_load<Contact>("Contact", 6);
        this->add_load<ContactSelf>("ContactSelf", 6);
        this->add_load<Pressure>("Pressure", 1);
    }

    Registry &registry()
    {
        static Registry types;
        return types;
    }

    std::string write_definition(const AssemblyDefinition &p_definition)
    {
        Writer out;
        p_definition.serialize(out);
        return std::move(out.m_data);
    }

    AssemblyDefinition read_definition(const std::string_view p_data)
    {
        Reader in(p_data);
        auto definition = AssemblyDefinition::deserialize(in);
        in.finish();
        return definition;
    }
} // namespace torchfea::archive
