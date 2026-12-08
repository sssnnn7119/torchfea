#pragma once

#include <torch/types.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace torchfea::detail
{
    /// Finds the rows belonging to a named element set in one element block.
    ///
    /// @param[in] p_labels Element labels in connectivity row order.
    /// @param[in] p_requested Labels in the set, possibly repeated or from other blocks.
    /// @return Matching CPU row indices in connectivity order, with each row included once.
    inline torch::Tensor element_label_rows(const torch::Tensor &p_labels, const torch::Tensor &p_requested)
    {
        const auto labels = p_labels.cpu();
        const auto requested = p_requested.cpu();
        if (labels.dim() == 1 && labels.scalar_type() == torch::kLong && requested.scalar_type() == torch::kLong)
        {
            const auto source = labels.resolve_neg().contiguous();
            const auto targets = requested.resolve_neg().contiguous();
            if (source.numel() == 0 || targets.numel() == 0)
            {
                return torch::empty({0}, torch::kLong);
            }
            const auto *target = targets.const_data_ptr<int64_t>();
            const auto [first, last] = std::minmax_element(target, target + targets.numel());
            // Unsigned subtraction also handles negative labels and the full int64 range.
            const auto offset = [low = static_cast<uint64_t>(*first)](int64_t p_label) {
                return static_cast<uint64_t>(p_label) - low;
            };
            const auto span = offset(*last);
            if (span < static_cast<uint64_t>(source.numel()) + static_cast<uint64_t>(targets.numel()))
            {
                std::vector<uint8_t> member(span + 1);
                for (int64_t i = 0; i < targets.numel(); ++i)
                {
                    member[offset(target[i])] = 1;
                }
                const auto *label = source.const_data_ptr<int64_t>();
                std::vector<int64_t> rows;
                rows.reserve(std::min(source.numel(), targets.numel()));
                for (int64_t i = 0; i < source.numel(); ++i)
                {
                    const auto index = offset(label[i]);
                    if (index <= span && member[index])
                    {
                        rows.push_back(i);
                    }
                }
                return torch::tensor(rows, torch::kLong);
            }
        }
        return torch::nonzero(torch::isin(labels, requested)).select(1, 0);
    }
} // namespace torchfea::detail
