#include "model/elements/base.h"
#include "model/elements/materials/factory.h"

namespace torchfea
{
    BaseElement::BaseElement(const ReferenceCell &p_cell, const ElementBlock &p_block,
                             const std::optional<MaterialRegion> &p_region, at::Device p_device)
        : m_material(make_material(p_block, p_region, p_device))
    {
        const auto width = static_cast<int64_t>(p_cell.m_coefficients.size());
        m_nodes = at::tensor(p_block.m_indices, at::kLong).view({-1, width});
    }
} // namespace torchfea
