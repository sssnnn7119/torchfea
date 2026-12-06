#pragma once
#include "utils/tensor.h"
#include <tuple>

namespace torchfea
{
    /// Elevates selected linear solid blocks, sharing mid-edge nodes across blocks.
    /// @param[in] p_nodes Original node coordinates (N by 3).
    /// @param[in] p_types Linear cell type for each connectivity block.
    /// @param[in] p_cells Local vertex indices for each block.
    /// @param[in] p_sets Node sets to extend when both endpoints belong to the set.
    /// @return New nodes, quadratic type names, connectivity, directed midpoint table and amended sets.
    std::tuple<Tensor, std::vector<std::string>, std::vector<Tensor>, Tensor, std::vector<Tensor>>
    quadratic_mesh(const Tensor &p_nodes, const std::vector<std::string> &p_types, at::TensorList p_cells,
                   at::TensorList p_sets);

    /// Finds faces incident to exactly one element within this block.
    /// @param[in] p_cells CPU connectivity indexed by local element row.
    /// @param[in] p_type Abaqus reference-cell name defining the side order.
    /// @return Element rows for each reference side in order, including empty sides.
    std::vector<Tensor> exterior_faces(const Tensor &p_cells, const std::string &p_type);

    /// Collects oriented faces for a selection of element labels, in original row order.
    /// @param[in] p_cells Local cell connectivity.
    /// @param[in] p_labels Original element labels in row order.
    /// @param[in] p_selection Original labels selected by the caller.
    /// @param[in] p_type Reference-cell type.
    /// @param[in] p_side Zero-based local side identifier.
    /// @return Face connectivity, or an empty tensor when the selection misses this block.
    Tensor select_faces(const Tensor &p_cells, const Tensor &p_labels, const Tensor &p_selection,
                        const std::string &p_type, int64_t p_side);

    /// Collects nonempty surface connectivity by T3, T6, Q4 and Q8 type in that order.
    /// @param[in] p_cells Surface connectivity blocks.
    /// @return Concatenated blocks, preserving order within each surface type.
    std::vector<Tensor> merge_surface_cells(at::TensorList p_cells);
}
