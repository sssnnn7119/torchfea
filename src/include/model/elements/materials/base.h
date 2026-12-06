#pragma once
#include "model/elements/materials/material_response.h"
#include <vector>

namespace torchfea
{
    /// Evaluates strain energy, stress and tangent at an element's quadrature points.
    class BaseMaterial
    {
      public:
        /// Evaluates a batch from a block with the original parameter storage order.
        /// @param[in] p_gradient Deformation gradients [quadrature, cell, spatial, reference].
        /// @param[in] p_first_cell First cell in the batch.
        /// @param[in] p_total_cells Number of cells assigned to this material.
        /// @param[in] p_derivatives Requests first Piola stress.
        /// @param[in] p_tangent Requests the consistent material tangent.
        /// @return Energy density, stress and tangent in the solid integration convention.
        MaterialResponse evaluate(const Tensor &p_gradient, int64_t p_first_cell, int64_t p_total_cells,
                                  bool p_derivatives, bool p_tangent) const;
        /// Releases the material and any retained parameter tensors.
        virtual ~BaseMaterial() = default;

      protected:
        /// Retains the constitutive parameters and their tensor graphs.
        /// @param[in] p_parameters Parameter tensors in constitutive argument order.
        /// @param[in] p_cell_parameters Indicates that each scalar field is indexed by cell.
        explicit BaseMaterial(at::TensorList p_parameters, bool p_cell_parameters = false);
        /// Returns a field supplied at the evaluation boundary.
        /// @param[in] p_parameter Scalar, quadrature or cell parameter field.
        /// @param[in] p_gradient Deformation gradients in quadrature and cell order.
        /// @return Field broadcast over the quadrature and cell dimensions.
        static Tensor parameter_field(const Tensor &p_parameter, const Tensor &p_gradient);
        std::vector<Tensor> m_parameters;

      private:
        /// Evaluates the model with the selected parameter values for the current batch.
        /// @param[in] p_gradient Deformation gradients [quadrature, cell, spatial, reference].
        /// @param[in] p_parameters Parameter tensors already selected for this batch.
        /// @param[in] p_derivatives Requests first Piola stress.
        /// @param[in] p_tangent Requests the consistent material tangent.
        /// @return Response for this batch.
        virtual MaterialResponse evaluate_field(const Tensor &p_gradient, at::TensorList p_parameters,
                                                bool p_derivatives, bool p_tangent) const = 0;
        /// Identifies parameters shared by the whole material independently of quadrature or cell indices.
        /// @param[in] p_index Parameter index in constitutive argument order.
        /// @return Whether the parameter is a vector of model coefficients.
        virtual bool coefficient_list(size_t p_index) const;
        bool m_cell_parameters;
    };
} // namespace torchfea
