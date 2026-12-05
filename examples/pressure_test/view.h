#pragma once
#include "torchfea.h"
#include <span>
#include <filesystem>
/// Displays the deformed exterior followed by the undeformed tetrahedral mesh.
/// @param[in] p_mesh Borrowed reference coordinates and connectivity.
/// @param[in] p_displacement Nodal displacement in mesh row order.
/// @param[in] p_render_dir Optional output directory for offscreen PNG views.
void show_mesh(const torchfea_mesh_view &p_mesh, std::span<const double> p_displacement,
               const std::filesystem::path &p_render_dir);
