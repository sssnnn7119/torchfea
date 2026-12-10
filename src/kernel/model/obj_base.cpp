#include "model/obj_base.h"

#include "model/assembly.h"

namespace torchfea
{

    void BaseObj::set_RGC_index(const int64_t p_index)
    {
        this->m_RGC_index = p_index;
    }
    std::vector<torch::Tensor> &BaseObj::set_required_DoFs(
        std::vector<torch::Tensor> &p_RGC_remain_index) const
    {
        return p_RGC_remain_index;
    }
    std::vector<torch::Tensor> &BaseObj::modify_RGC(std::vector<torch::Tensor> &p_RGC) const
    {
        return p_RGC;
    }
    void BaseObj::initialize(Assembly &p_assembly)
    {
        this->m_assembly = p_assembly.m_self;
        this->m_index_start = p_assembly.m_RGC_list_indexStart.at(this->m_RGC_index);
    }
    void BaseObj::reinitialize(const std::vector<torch::Tensor> &p_RGC)
    {
    }
    std::shared_ptr<Assembly> BaseObj::get_assembly() const
    {
        return std::shared_ptr<Assembly>(this->m_assembly);
    }

} // namespace torchfea
