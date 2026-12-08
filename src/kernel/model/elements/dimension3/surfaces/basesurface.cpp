#include "model/elements/dimension3/surfaces/basesurface.h"
#include "model/elements/dimension3/surfaces/triangle.h"
#include "model/elements/dimension3/surfaces/quadrilateral.h"
#include <functional>
#include <map>

namespace torchfea
{
    BaseSurface::BaseSurface(const ReferenceCell &p_rule) : m_rule(p_rule) {}

    void BaseSurface::initialize(Tensor p_elems, const Tensor &p_nodes)
    {
        this->m_elems = std::move(p_elems);
        const auto [values, derivatives] = this->shape_functions();
        this->m_shape_function_gaussian = {values.to(p_nodes), derivatives.to(p_nodes)};
        this->m_gaussian_weight = at::tensor(this->m_rule.get().m_weights, at::kDouble).to(p_nodes);
        this->m_det_Jacobian = BaseSurface::area_jacobian(p_nodes, this->m_elems, this->m_shape_function_gaussian.second);
    }

    Tensor BaseSurface::gaussian_points_position(const Tensor &p_nodes) const
    {
        return at::einsum("ga,eai->gei", {this->m_shape_function_gaussian.first, p_nodes.index({this->m_elems})});
    }

    Tensor BaseSurface::get_gaussian_normal(const Tensor &p_nodes) const
    {
        return BaseSurface::area_normals(p_nodes, this->m_elems, this->m_shape_function_gaussian.second);
    }

    const ReferenceCell &BaseSurface::reference() const
    {
        return this->m_rule.get();
    }

    std::pair<Tensor, Tensor> BaseSurface::shape_functions() const
    {
        return this->m_rule.get().shape_functions();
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
