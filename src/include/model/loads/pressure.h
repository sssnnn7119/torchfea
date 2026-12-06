#pragma once
#include "model/loads/base.h"

namespace torchfea
{
    /// Integrates a uniform scalar pressure over a named surface.
    class Pressure final : public ContinuousLoad
    {
      public:
        /// Returns the number of independent pressure parameters.
        size_t parameter_count() const override;
        /// Checks that the selected surface belongs to the placed mesh.
        /// @param[in] p_load The load's stored definition.
        /// @param[in] p_part Placed mesh with named surfaces.
        /// @param[in] p_reference_count Number of reference points.
        void validate_target(const Load &p_load, const Part &p_part, size_t p_reference_count) const override;
        /// Marks the nodes of all face types in the loaded surface.
        /// @param[in] p_load The load's stored definition.
        /// @param[in] p_part Placed mesh with named surfaces.
        /// @param[in,out] p_active Markers in global node order.
        void mark_nodes(const Load &p_load, const Part &p_part, std::vector<bool> &p_active) const override;

      private:
        /// Builds one pressure integration block per face width.
        /// @param[in] p_load The load's stored definition.
        /// @param[in] p_part Placed mesh with named surfaces.
        /// @param[in] p_reference Undeformed Cartesian coordinates in mesh order.
        /// @return Integration blocks in face-width order.
        std::vector<Component> integration_blocks(const Load &p_load, const Part &p_part,
                                                  const Tensor &p_reference) const override;
    };

    class PressureBlock final : public EnergyBlock
    {
      public:
        /// Builds pressure integration cells from the named surface.
        /// @param[in] p_faces Oriented triangle indices into the instance mesh.
        explicit PressureBlock(const std::vector<Face> &p_faces);
        /// Constructs the pressure block from triangle connectivity.
        ///
        /// @param[in] p_indices Zero-based indices into the corresponding data.
        /// @param[in] p_device Device of the assembled nodal coordinates.
        explicit PressureBlock(const std::vector<int32_t> &p_indices, at::Device p_device = at::kCPU);
        /// Evaluates the potential and its requested derivatives.
        ///
        /// @param[in] p_positions Current Cartesian coordinates in mesh order.
        /// @param[in] p_first_cell Offset of the first cell in the block.
        /// @param[in] p_derivatives Whether to compute the first derivative.
        /// @param[in] p_tangent Whether to assemble the tangent as well as the residual.
        /// @return Potential energy and the requested derivative fields.
        CellResponse evaluate(const Tensor &p_positions, int64_t p_first_cell, bool p_derivatives,
                              bool p_tangent = true) const override;
    };

    /// Pressure potential integrated over a mapped quadrilateral or quadratic triangle.
    class IsoparametricPressure final : public EnergyBlock
    {
        Tensor m_mapping, m_weights;

      public:
        /// Prepares pressure quadrature for an isoparametric face block.
        ///
        /// @param[in] p_width Width.
        /// @param[in] p_indices Zero-based indices into the corresponding data.
        /// @param[in] p_device Device used for native tensor operations.
        IsoparametricPressure(int p_width, const std::vector<int32_t> &p_indices, at::Device p_device = at::kCPU);
        /// Evaluates the potential and its requested derivatives.
        ///
        /// @param[in] p_positions Current Cartesian coordinates in mesh order.
        /// @param[in] p_first_cell Offset of the first cell in the block.
        /// @param[in] p_derivatives Whether to compute the first derivative.
        /// @param[in] p_tangent Whether to assemble the tangent as well as the residual.
        /// @return Potential energy and the requested derivative fields.
        CellResponse evaluate(const Tensor &p_positions, int64_t p_first_cell, bool p_derivatives,
                              bool p_tangent = true) const override;
    };

    /// Evaluates the public pressure energy or the analytic nodal force and tangent in local axis-major
    /// order.
    ///
    /// @param[in] p_positions Current Cartesian coordinates in mesh order.
    /// @param[in] p_faces Faces.
    /// @param[in] p_pressure Pressure magnitude on the oriented face.
    /// @param[in] p_offset Offset.
    /// @param[in] p_order Requested derivative order.
    /// @return Public pressure energy or the analytic nodal force and tangent in local axis-major order.
    std::vector<Tensor> surface_pressure(const Tensor &p_positions, at::TensorList p_faces,
                                         const Tensor &p_pressure, int64_t p_offset, int64_t p_order);
} // namespace torchfea
