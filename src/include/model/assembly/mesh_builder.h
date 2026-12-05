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
        void add_instance(const std::string &p_name, std::span<const double> p_coordinates);
        /// Appends local node indices for a solid block, surface or node set.
        void add_table(size_t p_instance, const std::string &p_name, const std::string &p_type,
                       std::span<const int32_t> p_indices);
        /// Transfers ownership of the validated mesh.
        Part finish() &&;
        /// Stores placed table names and local indices in archive order.
        static std::string encode_layout(const Part &p_part);
        /// Restores placed tables against the coordinate rows of a model archive.
        static Part decode_layout(const std::string &p_layout, std::span<const Point> p_nodes);
    };
} // namespace torchfea
