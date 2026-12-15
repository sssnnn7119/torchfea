#include "assembly/constraints/base.h"

#include "serialization/archive.h"

namespace torchfea
{
    ConstraintDefinition::Registry &ConstraintDefinition::_registry()
    {
        static Registry readers;
        return readers;
    }

    std::shared_ptr<const ConstraintDefinition> ConstraintDefinition::deserialize(archive::Reader &p_in)
    {
        return p_in.read(ConstraintDefinition::_registry());
    }
} // namespace torchfea
