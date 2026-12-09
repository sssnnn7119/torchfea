#pragma once

#ifdef TORCHFEA_HAS_CAD
#include "cad/history.h"
#endif
#include "controller.h"
#include "interfaces.h"
#include "model/assembly.h"
#include "model/boundarys/base.h"
#include "model/boundarys/boundary_condition.h"
#include "model/boundarys/boundary_condition_rp.h"
#include "model/constraints/base.h"
#include "model/constraints/couple.h"
#include "model/elements/base.h"
#include "model/elements/dimension3/c3d10.h"
#include "model/elements/dimension3/c3d15.h"
#include "model/elements/dimension3/c3d20.h"
#include "model/elements/dimension3/c3d4.h"
#include "model/elements/dimension3/c3d6.h"
#include "model/elements/dimension3/c3d8.h"
#include "model/elements/dimension3/element_3d.h"
#include "model/elements/materials/arruda_boyce.h"
#include "model/elements/materials/base.h"
#include "model/elements/materials/gent.h"
#include "model/elements/materials/invariant_hyperelastic.h"
#include "model/elements/materials/linear_elastic.h"
#include "model/elements/materials/mooney_rivlin.h"
#include "model/elements/materials/neo_hookean.h"
#include "model/elements/materials/neo_hookean_lnj.h"
#include "model/elements/materials/ogden.h"
#include "model/elements/materials/yeoh.h"
#include "model/instance.h"
#include "model/loads/base.h"
#include "model/loads/body_force.h"
#include "model/loads/concentrate_force.h"
#include "model/loads/contact.h"
#include "model/loads/contact_base.h"
#include "model/loads/contact_self.h"
#include "model/loads/continuous_load.h"
#include "model/loads/moment.h"
#include "model/loads/penalty_dof.h"
#include "model/loads/penalty_joint.h"
#include "model/loads/pressure.h"
#include "model/loads/single_dof_joint.h"
#include "model/loads/spherical_joint.h"
#include "model/loads/spring_rp_point.h"
#include "model/loads/spring_rp_rp.h"
#include "model/obj_base.h"
#include "model/part.h"
#include "model/reference_point.h"
#include "model/surfaces.h"
#include "model/work_condition.h"
#include "solver/base_solver.h"
#include "solver/static/solver.h"

#include <string_view>
#include <typeinfo>

namespace torchfea::detail
{
    /// Associates a linked C++ model type with its stable archive name.
    struct BuiltinType
    {
        /// Type information for matching an object's dynamic type.
        const std::type_info *m_type;
        /// Complete Python inheritance chain in the archive.
        std::string_view m_name;
        /// Tests whether an object inherits this built-in type.
        bool (*m_is_instance)(const Serializable &) noexcept;
        /// Final component of the archive name, computed during constant initialization.
        std::string_view m_short_name = Serializable::short_archive_name(m_name);
    };

    /// Builds a registry entry for a native model type.
    ///
    /// @tparam T Built-in model class with a stable archive name.
    /// @return Metadata for exact type lookup and inherited name lookup.
    template <class T>
    consteval BuiltinType builtin_type()
    {
        return {&typeid(T), T::m_archive_name.data(), [](const Serializable &p_object) noexcept {
                    return dynamic_cast<const T *>(&p_object) != nullptr;
                }};
    }

    /// Built-in model types recognized during archive lookup.
    inline constexpr BuiltinType builtin_types[] = {
        builtin_type<Serializable>(),
#ifdef TORCHFEA_HAS_CAD
        builtin_type<CADOperation>(),
        builtin_type<PrimitiveOperation>(),
        builtin_type<Box>(),
        builtin_type<Wedge>(),
        builtin_type<Cylinder>(),
        builtin_type<Sphere>(),
        builtin_type<Cone>(),
        builtin_type<Torus>(),
        builtin_type<StepImport>(),
        builtin_type<BooleanOperation>(),
        builtin_type<Fuse>(),
        builtin_type<Cut>(),
        builtin_type<Intersect>(),
        builtin_type<Fragment>(),
        builtin_type<TransformOperation>(),
        builtin_type<Translate>(),
        builtin_type<Rotate>(),
        builtin_type<Dilate>(),
        builtin_type<Mirror>(),
        builtin_type<CADHistory>(),
        builtin_type<CADModel>(),
        builtin_type<CADSetDefinition>(),
#endif
        builtin_type<FEAController>(),
        builtin_type<BaseSolver>(),
        builtin_type<StaticImplicitSolver>(),
        builtin_type<Assembly>(),
        builtin_type<Part>(),
        builtin_type<Surfaces>(),
        builtin_type<BaseElement>(),
        builtin_type<Element3D>(),
        builtin_type<C3D4>(),
        builtin_type<MaterialsBase>(),
        builtin_type<LinearElastic>(),
        builtin_type<BaseObj>(),
        builtin_type<Instance>(),
        builtin_type<ReferencePoint>(),
        builtin_type<BaseConstraint>(),
        builtin_type<Couple>(),
        builtin_type<BaseBoundary>(),
        builtin_type<BoundaryCondition>(),
        builtin_type<BoundaryConditionRp>(),
        builtin_type<BaseLoad>(),
        builtin_type<ContinuousLoad>(),
        builtin_type<ConcentrateForce>(),
        builtin_type<Pressure>(),
        builtin_type<BodyForce>(),
        builtin_type<PenaltyDof>(),
        builtin_type<Moment>(),
        builtin_type<SpringRpRp>(),
        builtin_type<SpringRpPoint>(),
        builtin_type<PenaltyJoint>(),
        builtin_type<SphericalJoint>(),
        builtin_type<SingleDoFJoint>(),
        builtin_type<ContactBase>(),
        builtin_type<Contact>(),
        builtin_type<ContactSelf>(),
        builtin_type<NeoHookean>(),
        builtin_type<NeoHookeanLnJ>(),
        builtin_type<InvariantHyperelastic>(),
        builtin_type<Ogden>(),
        builtin_type<Gent>(),
        builtin_type<MooneyRivlin>(),
        builtin_type<Yeoh>(),
        builtin_type<ArrudaBoyce>(),
        builtin_type<C3D6>(),
        builtin_type<C3D8>(),
        builtin_type<C3D10>(),
        builtin_type<C3D15>(),
        builtin_type<C3D20>(),
        builtin_type<WorkCondition>(),
    };
} // namespace torchfea::detail
