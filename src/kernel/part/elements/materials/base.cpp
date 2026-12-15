#include "part/elements/materials/base.h"

#include "serialization/archive.h"

namespace torchfea
{
    MaterialDefinition::Registry &MaterialDefinition::_registry()
    {
        static Registry readers;
        return readers;
    }

    std::shared_ptr<const MaterialDefinition> MaterialDefinition::deserialize(archive::Reader &p_in)
    {
        return p_in.read(MaterialDefinition::_registry());
    }
} // namespace torchfea
