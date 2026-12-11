#pragma once

#include "model/elements/base.h"
namespace torchfea
{
    /// Three-dimensional isoparametric solid.
    class Element3D : public BaseElement
    {
    public:
        using BaseElement::BaseElement;

    protected:
        /// Builds shape-function derivatives and weights at natural integration points.
        ///
        /// @param[in] p_coefficients Shape function polynomial coefficients [node,term].
        /// @param[in] p_points Natural integration coordinates [q,3].
        /// @param[in] p_weights Integration weights [q].
        /// @return Gradients and weights of the element integration rule.
        static SolidQuadrature make_rule(const torch::Tensor &p_coefficients, const torch::Tensor &p_points,
                                         const torch::Tensor &p_weights);
    };
}  // namespace torchfea
