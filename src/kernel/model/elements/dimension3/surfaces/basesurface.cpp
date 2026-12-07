#include "model/elements/dimension3/surfaces/basesurface.h"
#include "model/elements/dimension3/surfaces/triangle.h"
#include "model/elements/dimension3/surfaces/quadrilateral.h"
#include <functional>
#include <map>

namespace torchfea
{
    BaseSurface::BaseSurface(const ReferenceCell &p_rule) : m_rule(p_rule) {}

    void BaseSurface::initialize(Tensor elems, const Tensor &nodes)
    {
        _elems = std::move(elems);
        const auto [values, derivatives] = shape_functions();
        shape_function_gaussian = {values.to(nodes), derivatives.to(nodes)};
        gaussian_weight = at::tensor(m_rule.get().m_weights, at::kDouble).to(nodes);
        det_Jacobian = area_jacobian(nodes, _elems, shape_function_gaussian.second);
    }

    Tensor BaseSurface::gaussian_points_position(const Tensor &nodes) const
    {
        return at::einsum("ga,eai->gei", {shape_function_gaussian.first, nodes.index({_elems})});
    }

    Tensor BaseSurface::get_gaussian_normal(const Tensor &nodes) const
    {
        return area_normals(nodes, _elems, shape_function_gaussian.second);
    }

    const ReferenceCell &BaseSurface::reference() const
    {
        return m_rule.get();
    }

    std::pair<Tensor, Tensor> BaseSurface::shape_functions() const
    {
        return m_rule.get().shape_functions();
    }

    Tensor BaseSurface::area_jacobian(const Tensor &p_nodes, const Tensor &p_cells, const Tensor &p_gradients)
    {
        const auto tangents = at::einsum("gma,eai->geim", {p_gradients, p_nodes.index({p_cells})});
        return tangents.transpose(-1, -2).matmul(tangents).det().sqrt();
    }

    Tensor BaseSurface::area_normals(const Tensor &p_nodes, const Tensor &p_cells, const Tensor &p_gradient)
    {
        const auto tangents = at::einsum("gma,eai->gemi", {p_gradient, p_nodes.index({p_cells})});
        return at::cross(tangents.select(2, 0), tangents.select(2, 1), -1);
    }

    const BaseSurface &reference_surface(const std::string &p_name)
    {
        static const T3 t3;
        static const T6 t6;
        static const Q4 q4;
        static const Q8 q8;
        static const std::map<std::string, std::reference_wrapper<const BaseSurface>> surfaces{
            {"T3", t3}, {"T6", t6}, {"Q4", q4}, {"Q8", q8}};
        const auto found = surfaces.find(p_name);
        if (found == surfaces.end())
            throw std::invalid_argument("Unsupported element: " + p_name);
        return found->second.get();
    }
} // namespace torchfea
