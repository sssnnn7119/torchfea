#include "assembly/boundarys/base.h"

#include "serialization/archive.h"

namespace torchfea
{
    BoundaryDefinition::Registry &BoundaryDefinition::_registry()
    {
        static Registry readers;
        return readers;
    }

    std::shared_ptr<const BoundaryDefinition> BoundaryDefinition::deserialize(archive::Reader &p_in)
    {
        return p_in.read(BoundaryDefinition::_registry());
    }
} // namespace torchfea
