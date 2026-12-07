#pragma once
#include "model/assembly/reduced_coordinates.h"
#include "model/elements/base.h"
#include "model/loads/base.h"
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

    /// Assembles nodal and indexed contributions before reducing the RGC layout.
    class AssemblyAnalysis
    {
        friend class AssemblySnapshot;

        ReducedCoordinates m_coordinates;
        at::Device m_device;
        Tensor m_column_starts, m_axes;
        Tensor m_reference, m_device_reference;
        std::vector<std::unique_ptr<BaseElement>> m_elements;
        std::vector<RegisteredLoad> m_loads;
        /// Stores compressed row offsets per element block in assembly order.
        std::vector<Tensor> m_row_offsets;
        WorkCondition m_work_conditions;
        Sparse m_full_tangent;
        double m_load_factor = 1;

        /// Builds the compressed element tangent and maps local Hessian columns to its values.
        /// @param[in] p_node_count Total mesh nodes, including fixed and coupled nodes.
        void prepare_tangent(size_t p_node_count);
        /// Adds a batch of analytic nodal derivatives to the compressed tangent.
        /// @param[in] p_nodes Global node indices of the cells in this batch.
        /// @param[in] p_element_index Element block index in assembly order.
        /// @param[in] p_first_cell First connectivity row of this batch.
        /// @param[in] p_tangent Local tangent in [cell, row, column] order.
        void add_nodal_tangent(const Tensor &p_nodes, size_t p_element_index, int64_t p_first_cell,
                               const Tensor &p_tangent);
        /// Appends COO tangent entries in the full RGC layout.
        /// @param[in] p_tangent Sparse tangent supplied by a load.
        /// @param[in,out] p_entries Triplets accumulated for all indexed contributions.
        void append_tangent(const CoordinateTangent &p_tangent, std::vector<Triplet> &p_entries) const;

        /// Sums element and load potentials on the differentiable assembly state.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @return Scalar total potential energy.
        Tensor potential_energy(const Tensor &p_gc) const;

        /// Allocates RGC, initializes elements and loads, and determines the retained DOFs.
        /// @param[in] p_assembly AssemblySnapshot providing the execution device and load values.
        /// @param[in] p_reference Undeformed coordinates in mesh order.
        /// @param[in] p_load_parameters Differentiable load values in assembly order, or an undefined tensor
        ///                              to use the prescribed values.
        /// @param[in] p_with_tangent Whether to prepare the sparse nodal tangent.
        AssemblyAnalysis(const AssemblySnapshot &p_assembly, Tensor p_reference, const Tensor &p_load_parameters,
                         bool p_with_tangent);

      public:
        /// Returns the placed mesh used to initialize this analysis.
        /// @return Borrowed placed mesh in assembly node order.
        const Part &part() const { return *m_coordinates.m_part; }
        /// Returns the current reference coordinates on the execution device.
        /// @return Borrowed reference mesh retaining geometry derivatives.
        const Tensor &reference_nodes() const { return m_device_reference; }
        /// Returns the reference points in RGC order.
        /// @return Borrowed reference-point definitions.
        std::span<const ReferencePoint> reference_points() const { return m_coordinates.m_reference_points; }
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
        /// @return Reduced residual retaining derivatives through the kinematic map.
        Tensor assemble_force(const Tensor &p_gc) const;
        /// Expands generalized coordinates to the nodal displacement field.
        /// @param[in] p_generalized_coordinates Reduced translations and reference-point rotations.
        /// @return Cartesian displacements in node order.
        Tensor displacement(const Vector &p_generalized_coordinates) const;
    };
} // namespace torchfea
