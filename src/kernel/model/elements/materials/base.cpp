#include "model/elements/materials/base.h"

namespace torchfea
{
    BaseMaterial::BaseMaterial(at::TensorList p_parameters, bool p_cell_parameters)
        : m_parameters(p_parameters.vec()), m_cell_parameters(p_cell_parameters)
    {
    }

    bool BaseMaterial::coefficient_list(size_t) const
    {
        return false;
    }

    Tensor BaseMaterial::parameter_field(const Tensor &p_parameter, const Tensor &p_gradient)
    {
        const auto field = p_parameter.to(p_gradient.options());
        const auto points = p_gradient.size(0), cells = p_gradient.size(1);
        if (field.numel() == 1)
            return field.reshape({1, 1}).expand({points, cells});
        if (field.dim() == 1 && field.size(0) == points)
            return field.reshape({points, 1}).expand({points, cells});
        if (field.dim() == 1 && field.size(0) == cells)
            return field.reshape({1, cells}).expand({points, cells});
        TORCH_CHECK_VALUE(field.dim() == 2 && field.size(0) == points && field.size(1) == cells,
                          "Cannot broadcast material parameter to deformation field");
        return field;
    }

    MaterialResponse BaseMaterial::evaluate(const Tensor &p_gradient, int64_t p_first_cell,
                                            int64_t p_total_cells, bool p_derivatives, bool p_tangent) const
    {
        const auto points = p_gradient.size(0), count = p_gradient.size(1);
        std::vector<Tensor> parameters;
        parameters.reserve(m_parameters.size());
        for (size_t index = 0; index < m_parameters.size(); ++index)
        {
            auto field = m_parameters[index].to(p_gradient.options());
            if (coefficient_list(index))
            {
                parameters.push_back(std::move(field));
                continue;
            }
            if (m_cell_parameters)
            {
                parameters.push_back(field.narrow(0, p_first_cell, count).expand({points, count}));
                continue;
            }
            if (field.numel() == 1)
                field = field.reshape({1, 1});
            else if (field.dim() == 1 && field.size(0) == points)
                field = field.reshape({points, 1});
            else if (field.dim() == 1)
                field = field.unsqueeze(0);
            parameters.push_back(field.expand({points, p_total_cells}).narrow(1, p_first_cell, count));
        }
        return evaluate_field(p_gradient, parameters, p_derivatives, p_tangent);
    }
} // namespace torchfea
