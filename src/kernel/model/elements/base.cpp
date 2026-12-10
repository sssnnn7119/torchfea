#include "model/elements/base.h"
namespace torchfea
{
    ElementRuntime BaseElement::prepare(const torch::Tensor &p_nodes, const int64_t p_offset) const
    {
        const auto &definition = this->get_definition();
        const auto &rule = this->quadrature();
        TORCH_CHECK(definition.m_material && definition.m_elems.defined() &&
                        definition.m_elems.scalar_type() == torch::kLong && definition.m_elems.dim() == 2 &&
                        definition.m_elems.size(1) == rule.m_derivatives.size(1),
                    "Invalid solid element definition.");
        const auto nodes = definition.m_elems.to(p_nodes.device());
        const auto X = p_nodes.index_select(0, nodes.flatten()).view({nodes.size(0), nodes.size(1), 3});
        const auto derivatives = rule.m_derivatives.to(p_nodes);
        const auto jacobian = torch::einsum("eai,qaj->eqij", {X, derivatives});
        const auto det = torch::linalg_det(jacobian);
        TORCH_CHECK(det.gt(0).all().item<bool>(), "Nonpositive reference volume in solid element.");
        const auto indices = nodes.unsqueeze(-1) * 3 + torch::arange(3, nodes.options()) + p_offset;
        return {indices,
                ForceAndTangent::coo_indices(indices.flatten(1)),
                torch::einsum("qaj,eqji->eqai", {derivatives, torch::linalg_inv(jacobian)}),
                det * rule.m_weights.to(p_nodes),
                definition.m_material->build_runtime()};
    }
}  // namespace torchfea
