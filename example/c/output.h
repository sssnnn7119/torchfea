#ifndef TORCHFEA_EXAMPLE_OUTPUT_H
#define TORCHFEA_EXAMPLE_OUTPUT_H

#include "torchfea.h"

/// Reports an API failure on stderr and exits the command-line example.
/// @param[in] p_status Status returned by the preceding API call.
void run(torchfea_status p_status);

/// Combines a directory and a file name.
/// @param[in] p_directory Output directory.
/// @param[in] p_file File name.
/// @return Allocated path to release with free().
char *output_path(const char *p_directory, const char *p_file);

/// Writes a three-component field beside the corresponding reference nodes.
/// @param[in] p_directory Output directory.
/// @param[in] p_file CSV file name.
/// @param[in] p_columns Three comma-separated field names.
/// @param[in] p_nodes Reference positions [node,3].
/// @param[in] p_field Values in node-major order, three doubles per node.
void write_csv(const char *p_directory, const char *p_file, const char *p_columns,
               const torchfea_handle_tensor *p_nodes, const torchfea_handle_tensor *p_field);

/// Exports a solved step and selected instance displacements.
/// @param[in] p_output Output directory.
/// @param[in] p_name Work condition and file stem.
/// @param[in] p_controller Solved controller.
/// @param[in] p_instances Names in output order.
/// @param[in] p_count Number of instances.
/// @param[out] p_head Six RP1 translations and rotations, or NULL to omit them.
void save_result(const char *p_output, const char *p_name, torchfea_handle_fea_controller *p_controller,
                 const char *const *p_instances, size_t p_count, double *p_head);

#endif
