#pragma once
#include "model/part.h"
#include <span>
namespace torchfea
{
    /// Builds a contiguous mesh while retaining instance-local collections.
    class MeshBuilder
    {
        Part m_part;
        std::vector<std::pair<std::string, size_t>> m_offsets;

      public:
        /// Appends a placed instance and records its global node range.
        ///
        /// @param[in] p_name Registered name used for lookup.
        /// @param[in] p_coordinates Coordinates.
        void add_instance(const std::string &p_name, std::span<const double> p_coordinates);
        /// Appends local node indices for a solid block, surface or node set.
        ///
        /// @param[in] p_instance Instance.
        /// @param[in] p_name Registered name used for lookup.
        /// @param[in] p_type Type.
        /// @param[in] p_indices Zero-based indices into the corresponding data.
        void add_table(size_t p_instance, const std::string &p_name, const std::string &p_type,
                       std::span<const int32_t> p_indices);
        /// Transfers ownership of the validated mesh.
        ///
        /// @return Owned part with the assembled mesh and named regions.
        Part finish() &&;
        /// Stores placed table names and local indices in archive order.
        ///
        /// @param[in] p_part Part containing the mesh and its named regions.
        /// @return Serialized placement and connectivity metadata.
        static std::string encode_layout(const Part &p_part);
        /// Restores placed tables against the coordinate rows of a model archive.
        ///
        /// @param[in] p_layout Packed offsets and sizes describing the assembly.
        /// @param[in] p_nodes Nodal coordinates in mesh order.
        /// @return Part reconstructed from the layout and supplied coordinates.
        static Part decode_layout(const std::string &p_layout, std::span<const Point> p_nodes);
    };
} // namespace torchfea
