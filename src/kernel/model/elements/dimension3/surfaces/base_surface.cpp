#include "model/elements/dimension3/surfaces/base_surface.h"
#include <functional>
#include <map>

namespace torchfea
{
    BaseSurface::BaseSurface(const ReferenceCell &p_rule) : m_rule(p_rule) {}

    const ReferenceCell &BaseSurface::reference() const
    {
        return m_rule;
    }

    std::pair<Tensor, Tensor> BaseSurface::shape_functions() const
    {
        return m_rule.shape_functions();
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

    T3::T3() : BaseSurface(rule()) {}

    const ReferenceCell &T3::rule()
    {
        static const ReferenceCell cell{2,
                                        {{1, -1, -1}, {0, 1, 0}, {0, 0, 1}},
                                        {{0.3333333333333333, 0.3333333333333333, 0}},
                                        {0.5},
                                        {{0, 1, 2}}};
        return cell;
    }

    T6::T6() : BaseSurface(rule()) {}

    const ReferenceCell &T6::rule()
    {
        static const ReferenceCell cell{2,
                                        {{1, -3, -3, 4, 2, 2},
                                         {0, -1, 0, 0, 2, 0},
                                         {0, 0, -1, 0, 0, 2},
                                         {0, 4, 0, -4, -4, 0},
                                         {0, 0, 0, 4, 0, 0},
                                         {0, 0, 4, -4, 0, -4}},
                                        {{0.16666666666666666, 0.16666666666666666, 0},
                                         {0.6666666666666666, 0.16666666666666666, 0},
                                         {0.16666666666666666, 0.6666666666666666, 0}},
                                        {0.16666666666666666, 0.16666666666666666, 0.16666666666666666},
                                        {{0, 3, 5}, {1, 4, 3}, {2, 5, 4}, {3, 4, 5}}};
        return cell;
    }

    Q4::Q4() : BaseSurface(rule()) {}

    const ReferenceCell &Q4::rule()
    {
        static const ReferenceCell cell{2,
                                        {{0.25, -0.25, -0.25, 0.25},
                                         {0.25, 0.25, -0.25, -0.25},
                                         {0.25, 0.25, 0.25, 0.25},
                                         {0.25, -0.25, 0.25, -0.25}},
                                        {{-0.5773502691896258, -0.5773502691896258, 0},
                                         {0.5773502691896258, -0.5773502691896258, 0},
                                         {0.5773502691896258, 0.5773502691896258, 0},
                                         {-0.5773502691896258, 0.5773502691896258, 0}},
                                        {1, 1, 1, 1},
                                        {{0, 1, 2}, {0, 2, 3}}};
        return cell;
    }

    Q8::Q8() : BaseSurface(rule()) {}

    const ReferenceCell &Q8::rule()
    {
        static const ReferenceCell cell{2,
                                        {{-0.25, 0, 0, 0.25, 0.25, 0.25, -0.25, -0.25},
                                         {-0.25, 0, 0, -0.25, 0.25, 0.25, -0.25, 0.25},
                                         {-0.25, 0, 0, 0.25, 0.25, 0.25, 0.25, 0.25},
                                         {-0.25, 0, 0, -0.25, 0.25, 0.25, 0.25, -0.25},
                                         {0.5, 0, -0.5, 0, -0.5, 0, 0.5, 0},
                                         {0.5, 0.5, 0, 0, 0, -0.5, 0, -0.5},
                                         {0.5, 0, 0.5, 0, -0.5, 0, -0.5, 0},
                                         {0.5, -0.5, 0, 0, 0, -0.5, 0, 0.5}},
                                        {{-0.7745966692414834, -0.7745966692414834, 0},
                                         {0, -0.7745966692414834, 0},
                                         {0.7745966692414834, -0.7745966692414834, 0},
                                         {-0.7745966692414834, 0, 0},
                                         {0, 0, 0},
                                         {0.7745966692414834, 0, 0},
                                         {-0.7745966692414834, 0.7745966692414834, 0},
                                         {0, 0.7745966692414834, 0},
                                         {0.7745966692414834, 0.7745966692414834, 0}},
                                        {0.308641975308642, 0.49382716049382713, 0.308641975308642,
                                         0.49382716049382713, 0.7901234567901234, 0.49382716049382713,
                                         0.308641975308642, 0.49382716049382713, 0.308641975308642},
                                        {{0, 4, 7}, {1, 5, 4}, {2, 6, 5}, {3, 7, 6}, {7, 4, 5}, {7, 5, 6}}};
        return cell;
    }
} // namespace torchfea
