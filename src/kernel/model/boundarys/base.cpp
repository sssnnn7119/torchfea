#include "model/boundarys/base.h"
#include <algorithm>

namespace torchfea
{
    BaseBoundary::BaseBoundary(std::vector<int64_t> indexDoF, int64_t p_component_count)
        : indexDoF(std::move(indexDoF))
    {
        TORCH_CHECK_VALUE(std::ranges::all_of(this->indexDoF, [p_component_count](int64_t p_axis) {
                              return p_axis >= 0 && p_axis < p_component_count;
                          }),
                          "Invalid indexDoF");
    }

    int BaseBoundary::component_mask() const
    {
        int mask = 0;
        for (const auto axis : indexDoF)
            mask |= 1 << axis;
        return mask;
    }

    void BaseBoundary::clear_components(Tensor p_block) const
    {
        if (indexDoF.empty())
            return;
        const auto axes = at::tensor(indexDoF, p_block.options().dtype(at::kLong));
        if (index_nodes)
            p_block.index_put_({index_nodes->to(axes).flatten().unsqueeze(1), axes}, 0);
        else
            p_block.index_put_({axes}, 0);
    }

    std::vector<Tensor> BaseBoundary::modify_RGC(std::vector<Tensor> RGC) const
    {
        auto &target = RGC.at(_constraint_index);
        if (!indexDoF.empty())
        {
            target = target.clone();
            clear_components(target);
        }
        return RGC;
    }

    std::vector<Tensor> BaseBoundary::set_required_DoFs(std::vector<Tensor> RGC_remain_index) const
    {
        clear_components(RGC_remain_index.at(_constraint_index));
        return RGC_remain_index;
    }

    std::map<std::string, c10::IValue> BaseBoundary::_serialize() const
    {
        auto fields = BaseObj::_serialize();
        fields.emplace("indexDoF", indexDoF);
        return fields;
    }
} // namespace torchfea
