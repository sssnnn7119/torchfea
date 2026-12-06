#pragma once
#include "utils/tensor.h"
#include <memory>
#include <utility>
namespace torchfea
{
    /// Stores per-cell energy and the requested nodal derivatives before assembly.
    struct CellResponse
    {
        Tensor m_energy;   // [cell]
        Tensor m_residual; // [cell, row_dof]
        Tensor m_tangent;  // [cell, row_dof, column_dof]
    };

    /// Owns the connectivity and evaluates cell-level energy contributions.
    class EnergyBlock
    {
      public:
        /// Returns the initialized cell connectivity in mesh node order.
        /// @return Borrowed connectivity valid while the block retains its current cells.
        const Tensor &cells() const { return m_cells; }
        /// Gathers current nodes and evaluates a batch using the block's own connectivity.
        /// @param[in] p_nodes Current Cartesian positions in mesh order.
        /// @param[in] p_first_cell First cell in the batch.
        /// @param[in] p_count Number of cells in the batch.
        /// @param[in] p_derivatives Requests the residual.
        /// @param[in] p_tangent Requests the tangent with the residual.
        /// @return Cell energy and requested nodal derivatives.
        CellResponse evaluate_nodes(const Tensor &p_nodes, int64_t p_first_cell, int64_t p_count,
                                    bool p_derivatives, bool p_tangent = true) const
        {
            const auto connectivity = m_cells.narrow(0, p_first_cell, p_count);
            return evaluate(p_nodes.index({connectivity}), p_first_cell, p_derivatives, p_tangent);
        }
        /// Evaluates energy and, when requested, its analytic nodal derivatives.
        ///
        /// @param[in] p_positions Deformed positions for this batch [cell, node, axis].
        /// @param[in] p_first_cell First cell of this batch in the block.
        /// @param[in] p_derivatives Requests residual and tangent in node-major order.
        /// @param[in] p_tangent Whether to assemble the tangent as well as the residual.
        /// @return Per-cell contributions before load scaling and global assembly.
        virtual CellResponse evaluate(const Tensor &p_positions, int64_t p_first_cell,
                                      bool p_derivatives, bool p_tangent = true) const = 0;
        /// Releases the owned cell data.
        virtual ~EnergyBlock() = default;

      protected:
        /// Binds the integration block's connectivity once on its execution device.
        /// @param[in] p_cells Owned tensor of cell connectivity.
        void initialize_connectivity(Tensor p_cells)
        {
            m_cells = std::move(p_cells);
        }

      private:
        Tensor m_cells;
    };

    /// Holds one weighted element or load contribution to the assembly potential.
    struct EnergyTerm
    {
        std::unique_ptr<EnergyBlock> m_block;
        double m_scale;
        // Scalar row offsets within a tangent column, indexed by local column node, cell, row node.
        Tensor m_row_offsets;
        int64_t m_load_index = -1;
    };
} // namespace torchfea
