#include "part/elements/dimension3/element_energy.h"

#include "serialization/archive.h"

namespace torchfea
{
    ElementEnergyDefinition::Registry &ElementEnergyDefinition::_registry()
    {
        static Registry readers;
        return readers;
    }

    std::shared_ptr<const ElementEnergyDefinition> ElementEnergyDefinition::deserialize(archive::Reader &p_in)
    {
        return p_in.read(ElementEnergyDefinition::_registry());
    }
} // namespace torchfea
