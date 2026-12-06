#pragma once
#include "model/assembly/reduced_coordinates.h"
#include "model/energy_block.h"
#include "model/work_condition.h"
#include "types/sparse.h"
namespace torchfea
{
    /// Stores the assembled potential and its requested derivatives.
    struct Evaluation
    {
        double m_energy = 0;
        Vector m_residual;
        Sparse m_tangent;
    };

    // AssemblySnapshot uses a fixed nodal sparsity pattern and the exact constrained tangent B' K B + R x''.
    class Potential
    {
        friend class AssemblySnapshot;
        ReducedCoordinates m_coordinates;
        at::Device m_device;
        Tensor m_column_starts, m_axes;
        Tensor m_reference, m_device_reference, m_load_parameters;
        std::vector<EnergyTerm> m_terms;
        WorkCondition m_work_conditions;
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

        /// Binds the initialized assembly and prepares its sparse tangent.
        /// @param[in] p_coordinates Owned RGC layout and retained DOF map.
        /// @param[in] p_assembly AssemblySnapshot providing the execution device and load values.
        /// @param[in] p_reference Undeformed coordinates in mesh order.
        /// @param[in] p_device_reference Reference coordinates on the execution device.
        /// @param[in] p_terms Initialized solid and load blocks.
        /// @param[in] p_with_tangent Whether to prepare the sparse nodal tangent.
        Potential(ReducedCoordinates p_coordinates, const AssemblySnapshot &p_assembly, Tensor p_reference,
                  Tensor p_device_reference, std::vector<EnergyTerm> p_terms, bool p_with_tangent);

      public:
        /// Counts coordinates in the reduced potential.
        /// @return Reduced dimension.
        int size() const;
        /// Returns the device used to integrate and assemble the nodal equations.
        ///
        /// @return Device used to integrate and assemble the nodal equations.
        at::Device device() const { return m_device; }
        /// Returns the load values captured at initialization.
        const WorkCondition &work_conditions() const { return m_work_conditions; }
        /// Scales the applied loads for a continuation increment.
        ///
        /// @param[in] p_factor Fraction of the prescribed load reached by the solve.
        void set_load_factor(double p_factor);

        /// Assembles the total potential and requested derivatives.
        /// @param[in] p_generalized_coordinates Reduced translations and reference-point rotations.
        /// @param[in] p_derivatives Requests the tangent and kinematic derivatives.
        /// @return Energy and requested reduced equilibrium operators.
        Evaluation evaluate(const Vector &p_generalized_coordinates, bool p_derivatives);
        /// Assembles differentiable reduced forces using the initialized cell and coordinate data.
        /// @param[in] p_gc Independent generalized coordinates on the autograd graph.
        /// @param[in] p_loads Current load parameters in assembly order.
        /// @return Reduced residual retaining derivatives through the kinematic map.
        Tensor assemble_force(const Tensor &p_gc, const Tensor &p_loads) const;
        /// Evaluates forces using the loads captured during initialization.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @return Reduced residual.
        Tensor assemble_force(const Tensor &p_gc) const { return assemble_force(p_gc, m_load_parameters); }
        /// Expands generalized coordinates to the nodal displacement field.
        /// @param[in] p_generalized_coordinates Reduced translations and reference-point rotations.
        /// @return Cartesian displacements in node order.
        Tensor displacement(const Vector &p_generalized_coordinates) const;
    };
} // namespace torchfea
