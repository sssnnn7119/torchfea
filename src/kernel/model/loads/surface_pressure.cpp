#include "model/loads/surface_pressure.h"
#include "model/loads/pressure_block.h"
#include "model/loads/isoparametric_pressure.h"

namespace torchfea
{
    std::vector<Tensor> surface_pressure(const Tensor &p_positions, at::TensorList p_faces,
                                         const Tensor &p_pressure, int64_t p_offset, int64_t p_order)
    {
        TORCH_CHECK_VALUE(p_order >= 0 && p_order <= 2, "Invalid pressure derivative order");
        auto energy = at::zeros({}, p_positions.options());
        std::vector<Tensor> rows, forces, matrices, values;
        for (const auto &indices : p_faces)
        {
            const auto width = indices.size(1);
            const auto nodes = indices.to(at::kLong);
            const auto local = p_positions.index({nodes});
            std::unique_ptr<EnergyBlock> block;
            if (width == 3)
                block = std::make_unique<PressureBlock>(std::vector<int32_t>{});
            else
                block = std::make_unique<IsoparametricPressure>(width, std::vector<int32_t>{});
            const auto response = block->evaluate(local, 0, p_order > 0, p_order == 2);
            if (!p_order)
            {
                energy -= p_pressure * response.m_energy.sum();
                continue;
            }
            const auto axes = at::arange(3, nodes.options()).view({1, 3, 1});
            const auto dofs = (3 * nodes.unsqueeze(1) + axes + p_offset).flatten(1);
            rows.push_back(dofs.flatten());
            forces.push_back(-p_pressure *
                             response.m_residual.view({-1, width, 3}).transpose(1, 2).flatten());
            if (p_order == 2)
            {
                const auto row = dofs.unsqueeze(2).expand({-1, -1, 3 * width});
                matrices.push_back(at::stack({row.flatten(), row.transpose(1, 2).flatten()}));
                values.push_back(
                    -p_pressure *
                    response.m_tangent.view({-1, width, 3, width, 3}).permute({0, 2, 1, 4, 3}).flatten());
            }
        }
        if (!p_order)
            return {energy};
        TORCH_CHECK_VALUE(!rows.empty(), "Empty pressure surface");
        std::vector<Tensor> result{at::cat(rows), at::cat(forces)};
        if (p_order == 2)
        {
            result.push_back(at::cat(matrices, 1));
            result.push_back(at::cat(values));
        }
        return result;
    }
} // namespace torchfea
