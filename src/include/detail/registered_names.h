#pragma once

#include <map>
#include <set>
#include <string>
#include <vector>

namespace torchfea::detail
{
    /// Recovers traversal order for operations that accumulate or concatenate in registration order.
    ///
    /// @tparam T Value type held by the name lookup table.
    /// @param[in] p_items Current entries, including direct changes to the public map.
    /// @param[in] p_order Names recorded by the model's registration methods.
    /// @return Surviving registered names, then any directly inserted names in map order.
    template <class T>
    std::vector<std::string> registered_names(const std::map<std::string, T> &p_items,
                                              const std::vector<std::string> &p_order)
    {
        std::vector<std::string> names;
        names.reserve(p_items.size());
        for (const auto &name : p_order)
        {
            if (p_items.contains(name))
            {
                names.push_back(name);
            }
        }
        if (names.size() != p_items.size())
        {
            const std::set<std::string> registered(names.begin(), names.end());
            for (const auto &[name, value] : p_items)
            {
                if (!registered.contains(name))
                {
                    names.push_back(name);
                }
            }
        }
        return names;
    }
} // namespace torchfea::detail
