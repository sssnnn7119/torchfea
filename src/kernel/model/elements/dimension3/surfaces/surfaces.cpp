#include "model/elements/dimension3/surfaces/surfaces.h"

#include "model/elements/dimension3/surfaces/t3.h"
#include "model/elements/dimension3/surfaces/t6.h"
#include "model/elements/dimension3/surfaces/q4.h"
#include "model/elements/dimension3/surfaces/q8.h"

#include <stdexcept>
#include <vector>

namespace torchfea
{
    std::shared_ptr<BaseSurface> initialize_surfaces(const torch::Tensor &p_surface_elems)
    {
        const auto elem_type = p_surface_elems.size(1);
        std::shared_ptr<BaseSurface> surfaces;
        if (elem_type == 3)
        {
            surfaces = std::make_shared<T3>(p_surface_elems);
        }
        else if (elem_type == 6)
        {
            surfaces = std::make_shared<T6>(p_surface_elems);
        }
        else if (elem_type == 4)
        {
            surfaces = std::make_shared<Q4>(p_surface_elems);
        }
        else if (elem_type == 8)
        {
            surfaces = std::make_shared<Q8>(p_surface_elems);
        }
        else
        {
            throw std::invalid_argument("Unsupported surface element type: " + std::to_string(elem_type) +
                                        ".");
        }
        return surfaces;
    }

    std::vector<std::shared_ptr<BaseSurface>> merge_surfaces(
        const std::vector<std::shared_ptr<BaseSurface>> &p_surfaces)
    {
        if (p_surfaces.size() <= 1)
        {
            return p_surfaces;
        }
        std::vector<torch::Tensor> merged_elems_T3_list;
        std::vector<torch::Tensor> merged_elems_T6_list;
        std::vector<torch::Tensor> merged_elems_Q4_list;
        std::vector<torch::Tensor> merged_elems_Q8_list;
        for (size_t i = 0; i < p_surfaces.size(); ++i)
        {
            const auto &surface = *p_surfaces[i];
            if (typeid(surface) == typeid(T3))
            {
                merged_elems_T3_list.push_back(surface.m_elems);
            }
            else if (typeid(surface) == typeid(T6))
            {
                merged_elems_T6_list.push_back(surface.m_elems);
            }
            else if (typeid(surface) == typeid(Q4))
            {
                merged_elems_Q4_list.push_back(surface.m_elems);
            }
            else if (typeid(surface) == typeid(Q8))
            {
                merged_elems_Q8_list.push_back(surface.m_elems);
            }
            else
            {
                throw std::invalid_argument("Unsupported surface element type.");
            }
        }
        const auto merged_elems_T3 = merged_elems_T3_list.empty()
                                      ? torch::empty({0, 3}, torch::kLong)
                                      : torch::cat(merged_elems_T3_list, 0);
        const auto merged_elems_T6 = merged_elems_T6_list.empty()
                                      ? torch::empty({0, 6}, torch::kLong)
                                      : torch::cat(merged_elems_T6_list, 0);
        const auto merged_elems_Q4 = merged_elems_Q4_list.empty()
                                      ? torch::empty({0, 4}, torch::kLong)
                                      : torch::cat(merged_elems_Q4_list, 0);
        const auto merged_elems_Q8 = merged_elems_Q8_list.empty()
                                      ? torch::empty({0, 8}, torch::kLong)
                                      : torch::cat(merged_elems_Q8_list, 0);
        std::vector<std::shared_ptr<BaseSurface>> surfaces;
        if (merged_elems_T3.numel() > 0)
        {
            surfaces.push_back(std::make_shared<T3>(merged_elems_T3));
        }
        if (merged_elems_T6.numel() > 0)
        {
            surfaces.push_back(std::make_shared<T6>(merged_elems_T6));
        }
        if (merged_elems_Q4.numel() > 0)
        {
            surfaces.push_back(std::make_shared<Q4>(merged_elems_Q4));
        }
        if (merged_elems_Q8.numel() > 0)
        {
            surfaces.push_back(std::make_shared<Q8>(merged_elems_Q8));
        }
        return surfaces;
    }
} // namespace torchfea
