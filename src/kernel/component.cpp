#include "component.h"

#include "serialization/archive.h"

namespace torchfea
{
    void TaggedDefinition::serialize(archive::Writer &p_out) const
    {
        const auto record = p_out.begin_record(this->get_type());
        this->write_fields(p_out);
    }
} // namespace torchfea
