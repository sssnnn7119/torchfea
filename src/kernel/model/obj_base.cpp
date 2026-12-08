#include "model/obj_base.h"
#include "model/assembly.h"

namespace torchfea
{
    void BaseObj::set_RGC_index(int64_t p_index)
    {
        this->m_RGC_index = p_index;
    }

    void BaseObj::initialize(const Assembly &p_assembly)
    {
        this->m_assembly = std::cref(p_assembly);
        this->m_index_start = p_assembly.m_RGC_list_indexStart.at(this->m_RGC_index.value());
    }

    std::vector<at::Tensor> BaseObj::set_required_DoFs(std::vector<at::Tensor> p_RGC_remain_index) const
    {
        return p_RGC_remain_index;
    }

    std::vector<at::Tensor> BaseObj::modify_RGC(std::vector<at::Tensor> p_RGC) const
    {
        return p_RGC;
    }

    Serializable::Fields BaseObj::_serialize() const
    {
        return {{"enabled", this->m_enabled ? Field(*this->m_enabled) : Field{}},
                {"_RGC_requirements", this->m_RGC_requirements ? Field(*this->m_RGC_requirements) : Field{}}};
    }
} // namespace torchfea
