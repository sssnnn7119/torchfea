"""Material parameters are held by their material, separately for each element block."""

from .arruda_boyce import ArrudaBoyce as ArrudaBoyce
from .arruda_boyce import ArrudaBoyceDefinition as ArrudaBoyceDefinition
from .arruda_boyce import ArrudaBoyceParameters as ArrudaBoyceParameters
from .arruda_boyce import ArrudaBoyceRuntime as ArrudaBoyceRuntime
from .base import MaterialDefinition as MaterialDefinition
from .base import MaterialParameters as MaterialParameters
from .base import MaterialsBase as MaterialsBase
from .base import MaterialsBaseRuntime as MaterialsBaseRuntime
from .gent import Gent as Gent
from .gent import GentDefinition as GentDefinition
from .gent import GentParameters as GentParameters
from .gent import GentRuntime as GentRuntime
from .linear_elastic import LinearElastic as LinearElastic
from .linear_elastic import LinearElasticDefinition as LinearElasticDefinition
from .linear_elastic import LinearElasticParameters as LinearElasticParameters
from .linear_elastic import LinearElasticRuntime as LinearElasticRuntime
from .mooney_rivlin import MooneyRivlin as MooneyRivlin
from .mooney_rivlin import MooneyRivlinDefinition as MooneyRivlinDefinition
from .mooney_rivlin import MooneyRivlinParameters as MooneyRivlinParameters
from .mooney_rivlin import MooneyRivlinRuntime as MooneyRivlinRuntime
from .neo_hookean import NeoHookean as NeoHookean
from .neo_hookean import NeoHookeanDefinition as NeoHookeanDefinition
from .neo_hookean import NeoHookeanParameters as NeoHookeanParameters
from .neo_hookean import NeoHookeanRuntime as NeoHookeanRuntime
from .neo_hookean_lnj import NeoHookeanLnJ as NeoHookeanLnJ
from .neo_hookean_lnj import NeoHookeanLnJDefinition as NeoHookeanLnJDefinition
from .neo_hookean_lnj import NeoHookeanLnJParameters as NeoHookeanLnJParameters
from .neo_hookean_lnj import NeoHookeanLnJRuntime as NeoHookeanLnJRuntime
from .ogden import Ogden as Ogden
from .ogden import OgdenDefinition as OgdenDefinition
from .ogden import OgdenParameters as OgdenParameters
from .ogden import OgdenRuntime as OgdenRuntime
from .yeoh import Yeoh as Yeoh
from .yeoh import YeohDefinition as YeohDefinition
from .yeoh import YeohParameters as YeohParameters
from .yeoh import YeohRuntime as YeohRuntime

_materials = {
    model.__name__: model
    for model in (
        LinearElastic,
        NeoHookean,
        NeoHookeanLnJ,
        MooneyRivlin,
        Yeoh,
        Gent,
        ArrudaBoyce,
        Ogden,
    )
}
