#include "model/obj_base.h"
#include "model/assembly.h"

namespace torchfea
{
    void BaseObj::set_RGC_index(int64_t index)
    {
        _RGC_index = index;
    }

    void BaseObj::initialize(const Assembly &assembly)
    {
        _assembly = std::cref(assembly);
        _index_start = assembly._RGC_list_indexStart.at(_RGC_index.value());
    }

    std::vector<at::Tensor> BaseObj::set_required_DoFs(std::vector<at::Tensor> RGC_remain_index) const
    {
        return RGC_remain_index;
    }

    std::vector<at::Tensor> BaseObj::modify_RGC(std::vector<at::Tensor> RGC) const
    {
        return RGC;
    }

    Serializable::Fields BaseObj::_serialize() const
    {
        return {{"enabled", enabled ? Field(*enabled) : Field{}},
                {"_RGC_requirements", _RGC_requirements ? Field(*_RGC_requirements) : Field{}}};
    }
} // namespace torchfea
