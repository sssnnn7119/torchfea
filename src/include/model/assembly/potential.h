#pragma once
#include "model/assembly/evaluation.h"
#include "model/assembly/energy_term.h"
#include "model/assembly/reduced_coordinates.h"
namespace torchfea
{

    // Assembly uses a fixed nodal sparsity pattern and the exact constrained tangent B' K B + R x''.
    class Potential
    {
        friend class Assembly;
        ReducedCoordinates m_coordinates;
        at::Device m_device;
        Tensor m_column_starts, m_axes;
        std::vector<EnergyTerm> m_terms;
        Sparse m_full_tangent;
        Vector m_reference_force;
        double m_load_factor = 1;

        /// Builds the compressed nodal matrix and maps local Hessian columns to its values.
        /// @param[in] p_node_count Total mesh nodes, including fixed and coupled nodes.
        void prepare_tangent(size_t p_node_count);
        /// Adds a batch of analytic nodal derivatives to the global residual and tangent.
        /// @param[in] p_term_index Solid or pressure term in assembly order.
        /// @param[in] p_first_cell First connectivity row of this batch.
        /// @param[in] p_response Local residuals and tangents.
        /// @param[in,out] p_force Global nodal residual.
        void add_derivatives(size_t p_term_index, int64_t p_first_cell, const CellResponse &p_response,
                             Vector &p_force);

        /// Prepares solid and surface integration kernels.
        /// @param[in] p_assembly Assembly containing the mesh and configured analysis objects.
        explicit Potential(const Assembly &p_assembly);

      public:
        /// Counts coordinates in the reduced potential.
        /// @return Reduced dimension.
        int size() const;
        /// Returns the device used to integrate and assemble the nodal equations.
        ///
        /// @return Device used to integrate and assemble the nodal equations.
        at::Device device() const { return m_device; }
        /// Scales the applied loads for a continuation increment.
        ///
        /// @param[in] p_factor Fraction of the prescribed load reached by the solve.
        void set_load_factor(double p_factor);

        /// Assembles the total potential and requested derivatives.
        /// @param[in] p_generalized_coordinates Reduced translations and reference-point rotations.
        /// @param[in] p_derivatives Requests the tangent and kinematic derivatives.
        /// @return Energy and requested reduced equilibrium operators.
        Evaluation evaluate(const Vector &p_generalized_coordinates, bool p_derivatives);
        /// Expands generalized coordinates to the current mesh.
        /// @param[in] p_generalized_coordinates Reduced translations and reference-point rotations.
        /// @return Current Cartesian positions in node order.
        Tensor positions(const Vector &p_generalized_coordinates) const;
    };
} // namespace torchfea
