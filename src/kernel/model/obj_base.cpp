#include "model/obj_base.h"
#include "model/assembly.h"

namespace torchfea
{
    BaseObj::BaseObj()
    {
        enabled.set(true);
        _RGC_requirements.set(std::vector<int64_t>{0});
        _RGC_index.set({});
        _index_start.set({});
    }

    void BaseObj::set_RGC_index(int64_t index)
    {
        _RGC_index.set(index);
    }

    void BaseObj::initialize(const Assembly &assembly)
    {
        _assembly = std::cref(assembly);
        _index_start.set(_assembly->get()._RGC_list_indexStart.at(_RGC_index.get().toInt()));
    }

    std::vector<at::Tensor> BaseObj::set_required_DoFs(std::vector<at::Tensor> RGC_remain_index) const
    {
        return RGC_remain_index;
    }

    std::vector<at::Tensor> BaseObj::modify_RGC(std::vector<at::Tensor> RGC) const
    {
        return RGC;
    }

    std::map<std::string, c10::IValue> BaseObj::_serialize() const
    {
        return {{"enabled", enabled.get()}, {"_RGC_requirements", _RGC_requirements.get()}};
    }
} // namespace torchfea
