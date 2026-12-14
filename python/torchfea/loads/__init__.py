"""Load definitions select targets. WorkCondition supplies the load values."""

from .base import BaseLoad as BaseLoad
from .base import LoadDefinition as LoadDefinition
from .base import LoadParameters as LoadParameters
from .body_force import BodyForce as BodyForce
from .body_force import BodyForceDefinition as BodyForceDefinition
from .body_force import BodyForceParameters as BodyForceParameters
from .concentrate_force import ConcentrateForce as ConcentrateForce
from .concentrate_force import ConcentrateForceDefinition as ConcentrateForceDefinition
from .concentrate_force import ConcentrateForceParameters as ConcentrateForceParameters
from .contact import Contact as Contact
from .contact import ContactDefinition as ContactDefinition
from .contact import ContactParameters as ContactParameters
from .contact_base import ContactBase as ContactBase
from .contact_base import ContactBaseDefinition as ContactBaseDefinition
from .contact_base import ContactBaseParameters as ContactBaseParameters
from .contact_self import ContactSelf as ContactSelf
from .contact_self import ContactSelfDefinition as ContactSelfDefinition
from .contact_self import ContactSelfParameters as ContactSelfParameters
from .moment import Moment as Moment
from .moment import MomentDefinition as MomentDefinition
from .moment import MomentParameters as MomentParameters
from .penalty_dof import PenaltyDof as PenaltyDof
from .penalty_dof import PenaltyDofDefinition as PenaltyDofDefinition
from .penalty_dof import PenaltyDofParameters as PenaltyDofParameters
from .penalty_joint import PenaltyJoint as PenaltyJoint
from .penalty_joint import PenaltyJointDefinition as PenaltyJointDefinition
from .penalty_joint import PenaltyJointParameters as PenaltyJointParameters
from .pressure import Pressure as Pressure
from .pressure import PressureDefinition as PressureDefinition
from .pressure import PressureParameters as PressureParameters
from .single_dof_joint import SingleDoFJoint as SingleDoFJoint
from .single_dof_joint import SingleDoFJointDefinition as SingleDoFJointDefinition
from .single_dof_joint import SingleDoFJointParameters as SingleDoFJointParameters
from .spherical_joint import SphericalJoint as SphericalJoint
from .spherical_joint import SphericalJointDefinition as SphericalJointDefinition
from .spherical_joint import SphericalJointParameters as SphericalJointParameters
from .spring_rp_point import SpringRpPoint as SpringRpPoint
from .spring_rp_point import SpringRpPointDefinition as SpringRpPointDefinition
from .spring_rp_point import SpringRpPointParameters as SpringRpPointParameters
from .spring_rp_rp import SpringRpRp as SpringRpRp
from .spring_rp_rp import SpringRpRpDefinition as SpringRpRpDefinition
from .spring_rp_rp import SpringRpRpParameters as SpringRpRpParameters

_loads = {
    cls.__name__: cls
    for cls in (
        Pressure,
        ConcentrateForce,
        Moment,
        BodyForce,
        PenaltyDof,
        SpringRpRp,
        SpringRpPoint,
        SphericalJoint,
        SingleDoFJoint,
        Contact,
        ContactSelf,
    )
}
