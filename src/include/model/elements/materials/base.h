#pragma once
#include "utils/tensor.h"
#include "interfaces.h"
#include "model/elements/element_block.h"
#include "model/elements/material_region.h"
#include <memory>
#include <optional>
#include <vector>

namespace torchfea
{
    /// Stores the energy density, stress and tangent at each integration point.
    struct MaterialResponse
    {
        Tensor m_energy_density;
        Tensor m_stress;     // dW/dF [cell, reference axis, spatial axis]
        Tensor m_elasticity; // d²W/dF² [cell, ref, spatial, ref, spatial]
    };

    /// Evaluates constitutive laws at an element's quadrature points.
    class Materials_Base : public Serializable
    {
      public:
        /// Returns the persistent attributes of the base constitutive object.
        Fields _serialize() const override { return {}; }
        /// Evaluates a batch from a block with the original parameter storage order.
        /// @param[in] p_F Deformation gradients [quadrature, cell, spatial, reference].
        /// @param[in] p_first_cell First cell in the batch.
        /// @param[in] p_total_cells Number of cells assigned to this material.
        /// @param[in] p_derivatives Requests first Piola stress.
        /// @param[in] p_tangent Requests the consistent material tangent.
        /// @return Energy density, stress and tangent in the solid integration convention.
        MaterialResponse evaluate(const Tensor &p_F, int64_t p_first_cell, int64_t p_total_cells,
                                  bool p_derivatives, bool p_tangent) const;
        /// Releases the material and any retained parameter tensors.
        virtual ~Materials_Base() = default;

      protected:
        /// Collects parameter tensors from the named fields of the concrete material.
        /// @return Parameters in constitutive argument order.
        virtual std::vector<Tensor> _parameter_tensors() const = 0;

        /// Retains the constitutive parameters and their tensor graphs.
        /// @param[in] p_cell_parameters Indicates that each scalar field is indexed by cell.
        explicit Materials_Base(bool p_cell_parameters = false);
        /// Returns a field supplied at the evaluation boundary.
        /// @param[in] p_parameter Scalar, quadrature or cell parameter field.
        /// @param[in] p_F Deformation gradients in quadrature and cell order.
        /// @return Field broadcast over the quadrature and cell dimensions.
        static Tensor parameter_field(const Tensor &p_parameter, const Tensor &p_F);

      private:
        bool m_cell_parameters;

        /// Evaluates the model with the selected parameter values for the current batch.
        /// @param[in] p_F Deformation gradients [quadrature, cell, spatial, reference].
        /// @param[in] p_parameters Parameter tensors already selected for this batch.
        /// @param[in] p_derivatives Requests first Piola stress.
        /// @param[in] p_tangent Requests the consistent material tangent.
        /// @return Response for this batch.
        virtual MaterialResponse evaluate_field(const Tensor &p_F, at::TensorList p_parameters,
                                                bool p_derivatives, bool p_tangent) const = 0;
        /// Identifies parameters shared by the whole material independently of quadrature or cell indices.
        /// @param[in] p_index Parameter index in constitutive argument order.
        /// @return Whether the parameter is a vector of model coefficients.
        virtual bool coefficient_list(size_t p_index) const;
    };

    /// Builds the constitutive object from an imported block or a named material region.
    /// @param[in] p_block Element block with parameters in input order.
    /// @param[in] p_region Optional override for the material assigned to these cells.
    /// @param[in] p_device Device of the reference geometry.
    /// @return Material owned by the numerical element block.
    std::unique_ptr<Materials_Base> make_material(const ElementBlock &p_block,
                                                const std::optional<MaterialRegion> &p_region,
                                                at::Device p_device);
} // namespace torchfea
