#include "model/boundarys/base.h"
#include <algorithm>

namespace torchfea
{
    BaseBoundary::BaseBoundary(std::vector<int64_t> p_indexDoF, int64_t p_component_count)
        : m_indexDoF(std::move(p_indexDoF))
    {
        TORCH_CHECK_VALUE(std::ranges::all_of(this->m_indexDoF, [p_component_count](int64_t p_axis) {
                              return p_axis >= 0 && p_axis < p_component_count;
                          }),
                          "Invalid indexDoF");
    }

    int BaseBoundary::component_mask() const
    {
        int mask = 0;
        for (const auto axis : this->m_indexDoF)
            mask |= 1 << axis;
        return mask;
    }

    void BaseBoundary::clear_components(Tensor p_block) const
    {
        if (this->m_indexDoF.empty())
            return;
        const auto axes = at::tensor(this->m_indexDoF, p_block.options().dtype(at::kLong));
        if (this->m_index_nodes)
            p_block.index_put_({this->m_index_nodes->to(axes).flatten().unsqueeze(1), axes}, 0);
        else
            p_block.index_put_({axes}, 0);
    }

    std::vector<Tensor> BaseBoundary::modify_RGC(std::vector<Tensor> p_RGC) const
    {
        auto &target = p_RGC.at(this->m_constraint_index);
        if (!this->m_indexDoF.empty())
        {
            target = target.clone();
            this->clear_components(target);
        }
        return p_RGC;
    }

    std::vector<Tensor> BaseBoundary::set_required_DoFs(std::vector<Tensor> p_RGC_remain_index) const
    {
        this->clear_components(p_RGC_remain_index.at(this->m_constraint_index));
        return p_RGC_remain_index;
    }

    Serializable::Fields BaseBoundary::_serialize() const
    {
        auto fields = this->BaseObj::_serialize();
        fields.emplace("indexDoF", this->m_indexDoF);
        return fields;
    }
} // namespace torchfea
