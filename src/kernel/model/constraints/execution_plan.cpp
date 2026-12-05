#include "model/constraints/execution_plan.h"
#include <map>
#include <set>
#include <unordered_map>

namespace torchfea
{
    std::vector<int64_t> constraint_order(const std::vector<std::string> &p_names, at::TensorList p_reads,
                                          at::TensorList p_writes)
    {
        const size_t count = p_names.size();
        TORCH_CHECK_VALUE(p_reads.size() == count && p_writes.size() == count, "Invalid constraint lists");
        std::unordered_map<int64_t, size_t> owners;
        for (size_t index = 0; index < count; ++index)
        {
            const auto writes = p_writes[index].to(at::kCPU, at::kLong).contiguous();
            for (int64_t dof : std::span(writes.const_data_ptr<int64_t>(), writes.numel()))
            {
                const auto [owner, fresh] = owners.emplace(dof, index);
                TORCH_CHECK_VALUE(fresh || owner->second == index, "Dependent DoF ", dof,
                                  " is written by both constraints '", p_names[owner->second], "' and '",
                                  p_names[index], "'.");
            }
        }
        std::vector<std::set<size_t>> consumers(count);
        std::vector<size_t> indegree(count);
        std::set<std::pair<std::string, size_t>> ready;
        for (size_t index = 0; index < count; ++index)
        {
            const auto reads = p_reads[index].to(at::kCPU, at::kLong).contiguous();
            for (int64_t dof : std::span(reads.const_data_ptr<int64_t>(), reads.numel()))
            {
                const auto owner = owners.find(dof);
                if (owner != owners.end() && owner->second != index &&
                    consumers[owner->second].insert(index).second)
                    ++indegree[index];
            }
            if (!indegree[index])
                ready.emplace(p_names[index], index);
        }
        std::vector<int64_t> order;
        while (!ready.empty())
        {
            const size_t next = ready.begin()->second;
            ready.erase(ready.begin());
            order.push_back(next);
            for (size_t consumer : consumers[next])
                if (!--indegree[consumer])
                    ready.emplace(p_names[consumer], consumer);
        }
        TORCH_CHECK_VALUE(order.size() == count, "Kinematic constraint dependency cycle detected");
        return order;
    }
} // namespace torchfea
