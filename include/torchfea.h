#ifndef TORCHFEA_H
#define TORCHFEA_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#if defined(_WIN32)
#ifdef TORCHFEA_BUILDING_LIBRARY
#define TORCHFEA_API __declspec(dllexport)
#else
#define TORCHFEA_API __declspec(dllimport)
#endif
#else
#define TORCHFEA_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C"
{
#endif
/* C99 ABI. Arrays are contiguous, row-major, zero-based and in consistent model units.
   Mutations serialize per model. Each solve snapshots the model and owns its result.
   Finish using handles and borrowed views before destruction. */
#define TORCHFEA_ABI_VERSION 3
    typedef struct torchfea_model torchfea_model;
    typedef struct torchfea_archive_record torchfea_archive_record;
    typedef struct torchfea_result torchfea_result;
    /// Borrowed byte buffer. Size is measured in bytes.
    typedef struct torchfea_bytes
    {
        const uint8_t *data;
        size_t count;
    } torchfea_bytes;
    typedef struct torchfea_array
    {
        const double *data;
        size_t count;
    } torchfea_array;
    /// Placed coordinates of one instance in global axes, with three doubles per node.
    typedef struct torchfea_instance_mesh
    {
        const char *m_name;
        torchfea_array m_coordinates;
    } torchfea_instance_mesh;
    /// Borrows a local zero-based connectivity table. A null type denotes a node set.
    /// Solid types identify element blocks. T3, T6, Q4 and Q8 identify integration faces.
    typedef struct torchfea_mesh_table
    {
        size_t m_instance;
        const char *m_name;
        const char *m_type;
        const int32_t *m_indices;
        size_t m_count; /* number of indices, including all columns */
    } torchfea_mesh_table;
    typedef enum torchfea_status
    {
        TORCHFEA_OK,
        TORCHFEA_INVALID_ARGUMENT,
        TORCHFEA_FAILURE,
        TORCHFEA_INDEX_ERROR
    } torchfea_status;
    typedef enum torchfea_log_level
    {
        TORCHFEA_LOG_DEBUG = 10,
        TORCHFEA_LOG_INFO = 20,
        TORCHFEA_LOG_WARNING = 30,
        TORCHFEA_LOG_ERROR = 40,
        TORCHFEA_LOG_CRITICAL = 50
    } torchfea_log_level;
    /// Configures process-wide native logging (initially disabled).
    /// @param[in] p_level Minimum severity written to stderr.
    /// @param[in] p_log_path Optional UTF-8 file path opened for append, or NULL for console only.
    /// @param[in] p_file_level Minimum severity written to the log file.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_logger_enable(int32_t p_level, const char *p_log_path,
                                                         int32_t p_file_level);
    /// Silences native logging and closes the configured log file.
    TORCHFEA_API void torchfea_logger_disable(void);
    /// Sends a record through the configured console and file severity filters.
    /// @param[in] p_level Severity of this record.
    /// @param[in] p_name UTF-8 module name.
    /// @param[in] p_message UTF-8 message text.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_logger_log(int32_t p_level, const char *p_name,
                                                      const char *p_message);
    typedef struct torchfea_mesh_view
    {
        size_t m_node_count;
        const double *m_nodes; /* [node_count,3] */
        size_t m_element_count;
        const int32_t *m_elements; /* [element_count,4] */
        size_t m_face_count;
        const int32_t *m_faces; /* [face_count,3] */
    } torchfea_mesh_view;
    typedef struct torchfea_result_info
    {
        size_t m_node_count;
        int32_t m_iterations;
        double m_energy;
        double m_max_residual;
    } torchfea_result_info;
    typedef enum torchfea_item_kind
    {
        TORCHFEA_PRESSURE,
        TORCHFEA_BOUNDARY,
        TORCHFEA_REFERENCE_POINT,
        TORCHFEA_COUPLE,
        TORCHFEA_LOAD = TORCHFEA_PRESSURE
    } torchfea_item_kind;
    typedef struct torchfea_item_info
    {
        const char *name, *instance, *set_name;
        double value, location[3];
        int32_t reference;
    } torchfea_item_info;
    /// Borrows immutable solid connectivity of the requested type, in input order.
    /// @param[in] p_model Model retaining the connectivity.
    /// @param[in] p_type Element name (C3D4, C3D6, C3D8, C3D10, C3D15 or C3D20).
    /// @param[out] p_indices Receives zero-based row-major indices, NULL when empty.
    /// @param[out] p_count Receives the number of cells of this type.
    /// @param[out] p_width Receives the number of nodes per cell.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_mesh_cells(const torchfea_model *p_model, const char *p_type,
                                                     const int32_t **p_indices, size_t *p_count,
                                                     size_t *p_width);
    /// Registers a zero-displacement boundary on arbitrary nodal or reference point components.
    /// @param[in] p_model Target model.
    /// @param[in] p_instance Instance name for nodal boundaries, otherwise NULL.
    /// @param[in] p_node_set Node set for nodal boundaries, otherwise NULL.
    /// @param[in] p_reference Reference point index, or -1 for nodal boundaries.
    /// @param[in] p_axes Component mask, with bit i corresponding to indexDoF i.
    /// @param[in] p_name Boundary name.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_add_boundary_components(torchfea_model *p_model,
                                                                  const char *p_instance,
                                                                  const char *p_node_set, int32_t p_reference,
                                                                  int32_t p_axes, const char *p_name);
    typedef struct torchfea_continuation
    {
        double initial_increment, maximum_increment, minimum_increment, cutback_factor, growth_factor;
        int32_t maximum_cutbacks;
    } torchfea_continuation;
    /// Configures or reads the continuous-load increment controls of the model's static solver.
    ///
    /// @param[in] p_model Native model handle used for this operation.
    /// @param[in] p_options Solver or continuation settings.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_static_solver_set_continuation(torchfea_model *p_model,
                                                           const torchfea_continuation *p_options);
    /// Reads the load-stepping settings from the model.
    ///
    /// @param[in] p_model Native model handle used for this operation.
    /// @param[out] p_options Receives the load continuation settings.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_static_solver_get_continuation(const torchfea_model *p_model,
                                                           torchfea_continuation *p_options);
    /// Solves with registered loads and optional initial generalized coordinates. A null tolerance uses
    /// the configured Python convergence rule. A supplied tolerance bounds the converged residual.
    ///
    /// @param[in] p_model Native model handle used for this operation.
    /// @param[in] p_initial Starting coordinates in reduced degree-of-freedom order.
    /// @param[in] p_count Length of the optional initial coordinate vector.
    /// @param[in] p_tolerance Optional strict tolerance. Pass NULL to use the configured legacy convergence test.
    /// @param[out] p_out_result Receives an owned result handle. Release it with torchfea_result_free().
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_static_solver_solve_equilibrium(const torchfea_model *p_model,
                                                            const double *p_initial, size_t p_count,
                                                            const double *p_tolerance,
                                                            torchfea_result **p_out_result);
    /// Solves from optional initial reduced coordinates. A failed continuation returns its last accepted
    /// result.
    ///
    /// @param[in] p_model Native model handle used for this operation.
    /// @param[in] p_initial Starting coordinates in reduced degree-of-freedom order.
    /// @param[in] p_count Number of entries in the supplied buffer.
    /// @param[in] p_tolerance Residual tolerance for the equilibrium solve.
    /// @param[out] p_out_result Receives an owned result handle. Release it with torchfea_result_free().
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_static_solver_solve_from(const torchfea_model *p_model, const double *p_initial,
                                                     size_t p_count, double p_tolerance,
                                                     torchfea_result **p_out_result);
    /// Reads convergence and the achieved load factor of a complete or partial solve.
    ///
    /// @param[in] p_result Saved equilibrium fields and diagnostics.
    /// @param[out] p_converged Receives the convergence flag of the stored equilibrium.
    /// @param[out] p_factor Fraction of the prescribed load reached by the solve.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_result_convergence(const torchfea_result *p_result,
                                                             bool *p_converged, double *p_factor);
    /// Copies last accepted increment timings. Stage 0/1/2/3 denotes assembly/linear/search/step.
    ///
    /// @param[in] p_result Saved equilibrium fields and diagnostics.
    /// @param[in] p_stage Index of the recorded solver stage.
    /// @param[out] p_out Timing samples in seconds. Pass NULL with zero count to query the size.
    /// @param[in] p_count Number of entries in the supplied buffer.
    /// @param[out] p_size Receives the number of entries required.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_result_timings(const torchfea_result *p_result, int32_t p_stage,
                                                         double *p_out, size_t p_count, size_t *p_size);
    /// Loads a native result archive for postprocessing, without a retained factorization.
    /// @param[in] p_path UTF-8 archive path.
    /// @param[out] p_out Receives an owned result for torchfea_result_free.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_result_load(const char *p_path, torchfea_result **p_out);
    /// Reads the native wall-clock solve time in seconds.
    /// @param[in] p_result Converged result handle.
    /// @param[out] p_out Receives elapsed time in seconds.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_result_time(const torchfea_result *p_result, double *p_out);
    /// Borrows the immutable name of the model's C3D4 instance until model destruction.
    /// @param[in] p_model Native model handle.
    /// @param[out] p_out Receives a borrowed UTF-8 name.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_instance_name(const torchfea_model *p_model, const char **p_out);
    /// Expands reduced coordinates to Cartesian positions in mesh node order.
    /// @param[in] p_model Native model handle.
    /// @param[in] p_gc Contiguous reduced equilibrium coordinates.
    /// @param[in] p_count Number of input or output doubles.
    /// @param[out] p_out Writable node_count by 3 buffer in mesh order.
    /// @param[in] p_out_count Number of writable nodal coordinates.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_positions(const torchfea_model *p_model, const double *p_gc,
                                                    size_t p_count, double *p_out, size_t p_out_count);
    /// Creates an owned numerical model from a registered editable-assembly snapshot.
    TORCHFEA_API torchfea_status torchfea_model_from_definition(int64_t p_id, torchfea_model **p_out);
    /// Installs the compiled definition for the same placed geometry.
    TORCHFEA_API torchfea_status torchfea_model_apply_definition(torchfea_model *p_model, int64_t p_id);
    /// Applies material assignments and their design tensors from a compatible assembly snapshot.
    ///
    /// @param[in] p_model Native model handle used for this operation.
    /// @param[in] p_id Handle identifying a registered assembly snapshot.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_apply_material_snapshot(torchfea_model *p_model, int64_t p_id);
    /// Returns an owned reference to a live CPU load tensor. Release it with torchfea_tensor_free.
    TORCHFEA_API torchfea_status torchfea_assembly_get_load_tensor(const torchfea_model *p_model, size_t p_index, void **p_tensor);
    /// Replaces the load parameters with a borrowed CPU float64 tensor, retaining its gradient edges.
    TORCHFEA_API torchfea_status torchfea_assembly_set_load_tensor(torchfea_model *p_model, size_t p_index, const void *p_tensor);
    /// Replaces the numerical load parameters of a solver snapshot in assembly order.
    TORCHFEA_API torchfea_status torchfea_assembly_set_all_load_parameters(torchfea_model *p_model, torchfea_array p_values);
    /// Shares an immutable assembly with the LibTorch tensor operators.
    /// @param[in] p_model Native model to snapshot.
    /// @param[out] p_id Receives a process-local ID for torchfea_assembly_release_snapshot.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_share_snapshot(const torchfea_model *p_model, int64_t *p_id);
    /// Releases a tensor operator snapshot after dispatch.
    /// @param[in] p_id Snapshot ID from torchfea_assembly_share_snapshot.
    TORCHFEA_API void torchfea_assembly_release_snapshot(int64_t p_id);
    /// Copies the model setup, sharing the immutable mesh.
    /// @param[in] p_model Native model handle.
    /// @param[out] p_out Receives an independent model for torchfea_model_free.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_model_clone(const torchfea_model *p_model, torchfea_model **p_out);
    /// Reads the number of registered objects of a given kind.
    /// @param[in] p_model Native model handle.
    /// @param[in] p_kind Assembly object category.
    /// @param[out] p_out Receives the registered object count.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_item_count(const torchfea_model *p_model, torchfea_item_kind p_kind,
                                                     size_t *p_out);
    /// Reads an object. Strings are valid until the next item_info call on the same thread.
    /// @param[in] p_model Native model handle.
    /// @param[in] p_kind Assembly object category.
    /// @param[in] p_index Zero-based object index within its category.
    /// @param[out] p_out Receives the object description.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_get_item_info(const torchfea_model *p_model,
                                                        torchfea_item_kind p_kind, size_t p_index,
                                                        torchfea_item_info *p_out);
    /// Updates one registered pressure in insertion order.
    /// @param[in,out] p_model Native model handle.
    /// @param[in] p_index Zero-based object index within its category.
    /// @param[in] p_value Finite pressure in model units.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_set_pressure(torchfea_model *p_model, size_t p_index,
                                                       double p_value);
    /// Registers a body force (1), reference-point force (2), or reference-point moment (3).
    ///
    /// @param[in] p_model Native model handle used for this operation.
    /// @param[in] p_kind Native enum identifying the requested item type.
    /// @param[in] p_instance Instance.
    /// @param[in] p_set Name of the selected mesh region.
    /// @param[in] p_reference Index of the reference point in assembly order.
    /// @param[in] p_values Three Cartesian force, moment or body-force components.
    /// @param[in] p_name Registered name used for lookup.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_add_vector_load(torchfea_model *p_model, int32_t p_kind,
                                                          const char *p_instance, const char *p_set,
                                                          int32_t p_reference, const double *p_values,
                                                          const char *p_name);
    /// Reads a load's kind in registration order. Pressure is zero.
    ///
    /// @param[in] p_model Native model handle used for this operation.
    /// @param[in] p_index Zero-based entry within the selected collection.
    /// @param[out] p_kind Receives the native load kind at the specified index.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_load_kind(const torchfea_model *p_model, size_t p_index,
                                                    int32_t *p_kind);
    /// Adds or replaces a named set of zero-based node rows, or removes it when p_delete is nonzero.
    ///
    /// @param[in] p_model Native model handle used for this operation.
    /// @param[in] p_name Registered name used for lookup.
    /// @param[in] p_nodes Zero-based node indices to store in the set.
    /// @param[in] p_count Number of entries in the supplied buffer.
    /// @param[in] p_delete Nonzero to remove the named set.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_set_node_set(torchfea_model *p_model, const char *p_name,
                                                       const int32_t *p_nodes, size_t p_count,
                                                       int32_t p_delete);
    /// Sets all components of the selected load.
    ///
    /// @param[in] p_model Native model handle used for this operation.
    /// @param[in] p_index Zero-based entry within the selected collection.
    /// @param[in] p_values Values corresponding to the entries in index order.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_set_load_parameters(torchfea_model *p_model, size_t p_index,
                                                              torchfea_array p_values);
    /// Registers a named fixed boundary.
    /// @param[in,out] p_model Native model handle.
    /// @param[in] p_instance UTF-8 instance name.
    /// @param[in] p_set_name UTF-8 node set name.
    /// @param[in] p_name Optional UTF-8 registration name.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_add_named_boundary(torchfea_model *p_model, const char *p_instance,
                                                             const char *p_set_name, const char *p_name);
    /// Registers a named reference point and returns its native index.
    /// @param[in,out] p_model Native model handle.
    /// @param[in] p_x Reference X coordinate.
    /// @param[in] p_y Reference Y coordinate.
    /// @param[in] p_z Reference Z coordinate.
    /// @param[in] p_name Optional UTF-8 registration name.
    /// @param[out] p_out Receives the new reference index.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_add_named_reference_point(torchfea_model *p_model, double p_x, double p_y,
                                                              double p_z, const char *p_name, int32_t *p_out);
    /// Registers a named rigid coupling.
    /// @param[in,out] p_model Native model handle.
    /// @param[in] p_instance UTF-8 instance name.
    /// @param[in] p_set_name UTF-8 node set name.
    /// @param[in] p_reference Zero-based reference point index.
    /// @param[in] p_name Optional UTF-8 registration name.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_add_named_couple(torchfea_model *p_model, const char *p_instance,
                                                           const char *p_set_name, int32_t p_reference,
                                                           const char *p_name);
    /// Reads the configured convergence tolerance and iteration limit.
    /// @param[in] p_model Native model handle.
    /// @param[out] p_tolerance Maximum absolute reduced residual.
    /// @param[out] p_iterations Maximum Newton iteration count.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_static_solver_get_options(const torchfea_model *p_model,
                                                             double *p_tolerance, int32_t *p_iterations);
    /// Sets the convergence tolerance and iteration limit for this model.
    /// @param[in,out] p_model Native model handle.
    /// @param[in] p_tolerance Maximum absolute reduced residual.
    /// @param[in] p_iterations Maximum Newton iteration count.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_static_solver_set_options(torchfea_model *p_model, double p_tolerance,
                                                             int32_t p_iterations);

    /// Selects the execution device for static equilibrium and adjoint assembly on this model.
    /// @param[in,out] p_model Model whose future solves use this device (default CPU).
    /// @param[in] p_device Device name: cpu, cuda, or cuda:N. Host ABI arrays stay on the CPU.
    /// @return Status indicating success or an unavailable or invalid device.
    TORCHFEA_API torchfea_status torchfea_static_solver_set_device(torchfea_model *p_model, const char *p_device);
    /// Archives the model with an optional source snapshot.
    /// @param[in] p_model Native model handle.
    /// @param[in] p_path UTF-8 archive path.
    /// @param[in] p_include_source Includes the native source snapshot.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_model_save_with_options(const torchfea_model *p_model,
                                                             const char *p_path, bool p_include_source);
    /// Copies reduced coordinates. Pass NULL and a zero length to query the count.
    /// @param[in] p_result Converged result handle.
    /// @param[out] p_out Writable reduced coordinates, or NULL for a size query.
    /// @param[in] p_count Number of input or output doubles.
    /// @param[out] p_out_count Number of coordinate values.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_result_coordinates(const torchfea_result *p_result, double *p_out,
                                                      size_t p_count, size_t *p_out_count);
    /// Returns the ABI revision of the loaded library.
    /// @return ABI revision for comparison with TORCHFEA_ABI_VERSION.
    TORCHFEA_API uint32_t torchfea_library_version(void);
    /// Returns the last error on the calling thread.
    /// @return Borrowed UTF-8 description valid until the next failure on this thread.
    TORCHFEA_API const char *torchfea_library_error(void);
    /// Releases an owned model.
    /// @param[in] p_model Owned handle, or NULL.
    TORCHFEA_API void torchfea_model_free(torchfea_model *p_model);
    /// Releases an owned result.
    /// @param[in] p_result Owned handle, or NULL.
    TORCHFEA_API void torchfea_result_free(torchfea_result *p_result);
    /// Builds a common mesh for independent or mechanically coupled instances.
    /// @param[in] p_instances Placed meshes in redundant-coordinate order.
    /// @param[in] p_count Number of placed meshes.
    /// @param[in] p_tables Named local connectivity buffers, copied during this call.
    /// @param[in] p_table_count Number of tables, possibly zero.
    /// @param[out] p_out_model Owned model released by torchfea_model_free.
    /// @return Native status.
    TORCHFEA_API torchfea_status torchfea_assembly_create(const torchfea_instance_mesh *p_instances,
        size_t p_count, const torchfea_mesh_table *p_tables, size_t p_table_count, torchfea_model **p_out_model);
    /// Describes a scalar, vector or matrix parameter in row-major order.
    typedef struct torchfea_material_parameter
    {
        torchfea_array m_values;
        size_t m_rank;
        size_t m_shape[2];
    } torchfea_material_parameter;
    /// Adds or replaces a named material contribution on a placed solid block.
    /// @param[in,out] p_model Model owning the element block.
    /// @param[in] p_instance Instance name.
    /// @param[in] p_block Local element block name.
    /// @param[in] p_region Material region name.
    /// @param[in] p_law Constitutive class name, e.g. LinearElastic.
    /// @param[in] p_rows Zero-based local element rows, or NULL for the entire block.
    /// @param[in] p_row_count Number of local rows, zero for a whole-block assignment.
    /// @param[in] p_parameters Material tensors in constructor argument order.
    /// @param[in] p_count Number of parameters.
    /// @return Native status.
    TORCHFEA_API torchfea_status torchfea_assembly_set_block_material(torchfea_model *p_model, const char *p_instance,
        const char *p_block, const char *p_region, const char *p_law, const int32_t *p_rows, size_t p_row_count,
        const torchfea_material_parameter *p_parameters, size_t p_count);
    /// Sets the structural participation of a placed instance in the assembly.
    /// @param[in,out] p_model Model owning the instance.
    /// @param[in] p_name Placed instance name.
    /// @param[in] p_enabled Whether to assemble its solid elements.
    /// @return Native status.
    TORCHFEA_API torchfea_status torchfea_assembly_set_instance_enabled(torchfea_model *p_model, const char *p_name,
                                                               bool p_enabled);
    /// Saves a structured metadata record and optional native solver fields together in one NPZ archive.
    /// @param[in] p_path UTF-8 destination path.
    /// @param[in] p_document JSON value descriptor. Array descriptors reference buffers by index.
    /// @param[in] p_length Byte count of the descriptor.
    /// @param[in] p_arrays Raw array buffers borrowed for this call.
    /// @param[in] p_count Number of buffers.
    /// @param[in] p_model Optional model to save with the record. Supply at most one solver handle.
    /// @param[in] p_result Optional equilibrium result to save with the record.
    /// @param[in] p_include_source Include the build source snapshot when saving a model.
    /// @return Native status code.
    TORCHFEA_API torchfea_status torchfea_archive_write_record(const char *p_path, const char *p_document,
        size_t p_length, const torchfea_bytes *p_arrays, size_t p_count, const torchfea_model *p_model,
        const torchfea_result *p_result, bool p_include_source);
    /// Opens an archived definition or result metadata record.
    /// @param[in] p_path UTF-8 source path.
    /// @param[out] p_record Owned record, null on success when the archive has no structured record.
    /// @return Native status code.
    TORCHFEA_API torchfea_status torchfea_archive_read_record(const char *p_path, torchfea_archive_record **p_record);
    /// Borrows the JSON descriptor or an array from an opened record.
    /// @param[in] p_record Record that owns the returned storage.
    /// @param[in] p_index Zero selects the descriptor. Array index i is stored at i + 1.
    /// @param[out] p_view Byte span valid until the record is released.
    /// @return Native status code.
    TORCHFEA_API torchfea_status torchfea_archive_record_view(const torchfea_archive_record *p_record,
        size_t p_index, torchfea_bytes *p_view);
    /// Releases an archive record and its borrowed views.
    /// @param[in] p_record Record to release, or null.
    TORCHFEA_API void torchfea_archive_free_record(torchfea_archive_record *p_record);
    /// Reads source bytes embedded by the native archive writer.
    /// @param[in] p_path UTF-8 archive path.
    /// @param[out] p_text Owned source bytes, null when absent or stored in a legacy Python object.
    /// @param[out] p_length Byte count. Release p_text with torchfea_library_free_bytes.
    /// @return Native status code.
    TORCHFEA_API torchfea_status torchfea_archive_source(const char *p_path, char **p_text, size_t *p_length);

    /// Computes strict and result-compatibility CRC32 fingerprints of a serialized definition.
    /// @param[in] p_document UTF-8 JSON with root and classes; values use map entry lists and typed array references.
    /// @param[in] p_length Document byte count.
    /// @param[in] p_arrays Contiguous array byte buffers borrowed for the call.
    /// @param[in] p_count Number of buffers.
    /// @param[in] p_model Apply model identity rules. False hashes the literal value.
    /// @param[out] p_hashes Two uint32 values in strict, compatibility order.
    TORCHFEA_API torchfea_status torchfea_definition_hash(const char *p_document, size_t p_length,
        const torchfea_bytes *p_arrays, size_t p_count, bool p_model, uint32_t p_hashes[2]);

    /// Classifies one physical INP line and returns its normalized keyword for incremental editing.
    /// @param[in] p_text Line bytes.
    /// @param[in] p_length Byte length of the line.
    /// @param[out] p_fields JSON pair of line kind and keyword, owned by the caller.
    /// @param[out] p_size Byte length of the response released with torchfea_library_free_bytes.
    /// @return Status code.
    TORCHFEA_API torchfea_status torchfea_inp_classify_line(const char *p_text, size_t p_length,
                                                            char **p_fields, size_t *p_size);
    /// Parses document keywords into typed record fields and byte offsets for lossless editing.
    /// @param[in] p_text INP source bytes.
    /// @param[in] p_length Source length in bytes.
    /// @param[out] p_fields Owned array of JSON records, released with torchfea_library_free_bytes.
    /// @param[out] p_size Output length in bytes.
    TORCHFEA_API torchfea_status torchfea_inp_parse_document(const char *p_text, size_t p_length,
                                                             char **p_fields, size_t *p_size);
    /// Renders header options (0), data lines (1), canonical text (2), or lossless edited text (3).
    /// @param[in] p_record Serialized record fields and source metadata.
    /// @param[in] p_length Input length in bytes.
    /// @param[in] p_mode Requested output as described above.
    /// @param[out] p_fields Owned JSON result released by torchfea_library_free_bytes.
    /// @param[out] p_size Output length in bytes.
    TORCHFEA_API torchfea_status torchfea_inp_format_record(const char *p_record, size_t p_length, int p_mode,
                                                            char **p_fields, size_t *p_size);
    /// Build ordered part, material, assembly and step views from keyword descriptors.
    /// @param[in] p_request JSON descriptors.
    /// @param[in] p_length Input length in bytes.
    /// @param[out] p_data Owned JSON result released with torchfea_library_free_bytes.
    /// @param[out] p_size Output byte count.
    TORCHFEA_API torchfea_status torchfea_inp_views(const char *p_request,size_t p_length,char **p_data,size_t *p_size);
    /// Expand named and generated sets to sorted unique Abaqus labels.
    /// @param[in] p_request JSON descriptors.
    /// @param[in] p_length Input length in bytes.
    /// @param[out] p_data Owned JSON result released with torchfea_library_free_bytes.
    /// @param[out] p_size Output byte count.
    TORCHFEA_API torchfea_status torchfea_inp_set_labels(const char *p_request,size_t p_length,char **p_data,size_t *p_size);
    /// Builds a homogeneous placement matrix from Abaqus instance data.
    /// @param[in] p_translation Optional 3-component translation.
    /// @param[in] p_rotation Optional 7-component rotation (axis endpoints and degrees).
    /// @param[out] p_matrix Row-major 4x4 transform.
    TORCHFEA_API torchfea_status torchfea_inp_placement(const double *p_translation,const double *p_rotation,double *p_matrix);
    /// Imports editable solids, node and element sets, faces, densities and material assignments.
    /// @param[in] p_text INP source bytes.
    /// @param[in] p_length Source length in bytes.
    /// @param[out] p_data Owned JSON part table released by torchfea_library_free_bytes.
    /// @param[out] p_size Output byte count.
    TORCHFEA_API torchfea_status torchfea_inp_editable_parts(const char *p_text,size_t p_length,char **p_data,size_t *p_size);
    /// Exports zero-based mesh tables as a one-based Abaqus part.
    /// @param[in] p_fields JSON part name, nodes, blocks, sets and surfaces.
    /// @param[in] p_length Input byte count.
    /// @param[out] p_data Owned JSON string containing INP text, released by torchfea_library_free_bytes.
    /// @param[out] p_size Output byte count.
    TORCHFEA_API torchfea_status torchfea_inp_export_part(const char *p_fields,size_t p_length,char **p_data,size_t *p_size);
    /// Releases an owned byte buffer returned by the document API.
    /// @param[in] p_data Buffer returned by the library, or NULL.
    TORCHFEA_API void torchfea_library_free_bytes(char *p_data);

    /// Borrows the original input deck, valid for the lifetime of the model.
    /// @param[in] p_model Model to inspect.
    /// @param[out] p_text Source bytes, possibly empty for authored meshes.
    /// @param[out] p_size Number of source bytes.
    /// @return Native status.
    TORCHFEA_API torchfea_status torchfea_model_input_text(const torchfea_model *p_model, const char **p_text, size_t *p_size);
    /// Imports the C3D4 solid part and its named sets.
    /// @param[in] p_path UTF-8 filesystem path.
    /// @param[out] p_out_model Receives an owned handle for torchfea_model_free, or NULL on failure.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_model_read_inp(const char *p_path, torchfea_model **p_out_model);
    /// Constructs an analysis from a length-delimited INP deck in memory.
    /// @param[in] p_text Input bytes, borrowed for this call.
    /// @param[in] p_length Number of bytes.
    /// @param[out] p_out_model Owned handle released with torchfea_model_free.
    /// @return Native status.
    TORCHFEA_API torchfea_status torchfea_model_read_inp_text(const char *p_text, size_t p_length,
                                                        torchfea_model **p_out_model);
    /// Scans the byte ranges of Abaqus keyword headers and data records.
    /// @param[in] p_text Input bytes, borrowed for this call.
    /// @param[in] p_length Number of bytes.
    /// @param[out] p_offsets Header start, data start and end for each record. May be NULL to query size.
    /// @param[in] p_capacity Number of size_t elements available in p_offsets.
    /// @param[out] p_count Number of records.
    /// @return Native status.
    TORCHFEA_API torchfea_status torchfea_inp_records(const char *p_text, size_t p_length, size_t *p_offsets,
                                                      size_t p_capacity, size_t *p_count);

    /// Restores a native model archive.
    /// @param[in] p_path UTF-8 filesystem path.
    /// @param[out] p_out_model Receives an owned handle for torchfea_model_free, or NULL on failure.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_model_load(const char *p_path, torchfea_model **p_out_model);
    /// Adds a follower pressure to an oriented surface.
    /// @param[in,out] p_model Live model handle.
    /// @param[in] p_instance UTF-8 instance name.
    /// @param[in] p_surface UTF-8 element surface name.
    /// @param[in] p_pressure Finite pressure in model stress units.
    /// @param[in] p_name Optional UTF-8 load name. NULL assigns a name in insertion order.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_add_pressure(torchfea_model *p_model, const char *p_instance,
                                                       const char *p_surface, double p_pressure,
                                                       const char *p_name);
    /// Fixes all three translations of each node in a set.
    /// @param[in,out] p_model Live model handle.
    /// @param[in] p_instance UTF-8 instance name.
    /// @param[in] p_node_set UTF-8 node set name.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_fix_nodes(torchfea_model *p_model, const char *p_instance,
                                                    const char *p_node_set);
    /// Creates a reference point with three translation and three rotation coordinates.
    /// @param[in,out] p_model Live model handle.
    /// @param[in] p_x Reference X coordinate.
    /// @param[in] p_y Reference Y coordinate.
    /// @param[in] p_z Reference Z coordinate.
    /// @param[out] p_out_index Receives the zero-based reference point index.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_add_reference_point(torchfea_model *p_model, double p_x, double p_y,
                                                              double p_z, int32_t *p_out_index);
    /// Couples a set of nodes to the finite rotation of a reference point.
    /// @param[in,out] p_model Live model handle.
    /// @param[in] p_instance UTF-8 instance name.
    /// @param[in] p_node_set UTF-8 node set name.
    /// @param[in] p_reference Zero-based reference point index.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_couple(torchfea_model *p_model, const char *p_instance,
                                                 const char *p_node_set, int32_t p_reference);
    /// Archives the INP, analysis setup and native source snapshot.
    /// @param[in] p_model Live model handle.
    /// @param[in] p_path UTF-8 filesystem path.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_model_save(const torchfea_model *p_model, const char *p_path);
    /// Borrows immutable reference coordinates, C3D4 connectivity and optional exterior triangles.
    /// @param[in] p_model Live model handle.
    /// @param[in] p_surface Optional UTF-8 surface name. NULL omits faces.
    /// @param[out] p_out_view Borrowed arrays remain valid until model destruction.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_get_mesh(const torchfea_model *p_model, const char *p_surface,
                                               torchfea_mesh_view *p_out_view);
    /// Solves reduced static equilibrium.
    /// @param[in] p_model Live model handle.
    /// @param[in] p_load_parameters Flattened load parameter overrides in load insertion order. NULL uses
    /// saved values.
    /// @param[in] p_count Length of the override array, zero for NULL.
    /// @param[in] p_tolerance Maximum absolute reduced residual.
    /// @param[in] p_log_path Optional UTF-8 path for the iteration log.
    /// @param[out] p_out_result Receives an owned result for torchfea_result_free, or NULL on failure.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_static_solver_solve(const torchfea_model *p_model,
                                                const double *p_load_parameters, size_t p_count,
                                                double p_tolerance, const char *p_log_path,
                                                torchfea_result **p_out_result);
    /// Reads convergence statistics and the displacement row count.
    /// @param[in] p_result Owned equilibrium result.
    /// @param[out] p_out_info Receives the scale-independent array length and solver statistics.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_result_get_info(const torchfea_result *p_result,
                                                          torchfea_result_info *p_out_info);
    /// Writes the equilibrium state to a NumPy archive.
    /// @param[in] p_result Owned equilibrium result.
    /// @param[in] p_path UTF-8 filesystem path.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_result_save(const torchfea_result *p_result, const char *p_path);
    /// Copies nodal displacement to the caller.
    /// @param[in] p_result Owned equilibrium result.
    /// @param[out] p_out Writable [node_count,3] row-major buffer.
    /// @param[in] p_count Number of doubles in the output buffer.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_result_displacement(const torchfea_result *p_result, double *p_out,
                                                       size_t p_count);
    typedef struct torchfea_graph torchfea_graph;

    typedef enum torchfea_field
    {
        TORCHFEA_DISPLACEMENT,
        TORCHFEA_FORCE
    } torchfea_field;

    /// Creates an independent model with new reference nodes [N,3] and the same configuration.
    ///
    /// @param[in] p_model Native model handle used for this operation.
    /// @param[in] p_nodes Nodal coordinates in mesh order.
    /// @param[out] p_out Receives the owned copy of the model with the supplied coordinates.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_with_nodes(const torchfea_model *p_model, torchfea_array p_nodes,
                                                     torchfea_model **p_out);
    /// Copies the scalar load values stored at equilibrium. NULL output queries the count.
    ///
    /// @param[in] p_result Saved equilibrium fields and diagnostics.
    /// @param[out] p_out Packed load values. Pass NULL with zero count to query the size.
    /// @param[in] p_count Number of entries in the supplied buffer.
    /// @param[out] p_size Receives the number of entries required.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_result_loads(const torchfea_result *p_result, double *p_out,
                                                       size_t p_count, size_t *p_size);
    /// Borrows the saved load name until result destruction; older archives return NULL.
    ///
    /// @param[in] p_result Saved equilibrium fields and diagnostics.
    /// @param[in] p_index Zero-based entry within the selected collection.
    /// @param[out] p_out Receives the borrowed name, valid while the result is alive.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_result_load_name(const torchfea_result *p_result, size_t p_index,
                                                           const char **p_out);
    /// Evaluates the objective partials synchronously at the saved equilibrium.
    ///
    /// @param[in] p_context Caller-owned state passed to torchfea_static_solver_get_sensitivity().
    /// @param[out] p_gc Receives the objective gradient with respect to independent coordinates.
    /// @param[in] p_gc_count Number of independent coordinates.
    /// @param[out] p_design Receives the direct design gradient at fixed coordinates.
    /// @param[in] p_design_count Number of design variables.
    /// @return True when both output buffers have been filled successfully.
    typedef bool (*torchfea_objective_derivatives)(void *p_context, double *p_gc, size_t p_gc_count,
                                                   double *p_design, size_t p_design_count);
    /// Differentiates the contraction of the adjoint with the residual at fixed coordinates.
    ///
    /// @param[in] p_context Caller-owned state passed to torchfea_static_solver_get_sensitivity().
    /// @param[in] p_w Adjoint vector in independent coordinate order.
    /// @param[in] p_gc_count Number of components of the adjoint vector.
    /// @param[out] p_design Receives the design derivative of the residual contraction.
    /// @param[in] p_design_count Number of design variables.
    /// @return True when the output buffer has been filled successfully.
    typedef bool (*torchfea_work_derivative)(void *p_context, const double *p_w, size_t p_gc_count,
                                             double *p_design, size_t p_design_count);
    /// Factorizes the tangent, solves K W = -J/GC, and returns the sum of the direct and work derivatives.
    ///
    /// @param[in] p_model Native model handle used for this operation.
    /// @param[in] p_gc Independent generalized coordinates.
    /// @param[in] p_objective Callback providing the partial derivatives of the objective.
    /// @param[in] p_work Callback evaluating the design derivative of residual work.
    /// @param[in] p_context Caller-owned data passed through to the callbacks.
    /// @param[out] p_out Caller-provided output buffer.
    /// @param[in] p_design_count Design count.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_static_solver_get_sensitivity(const torchfea_model *p_model, torchfea_array p_gc,
                                                          torchfea_objective_derivatives p_objective,
                                                          torchfea_work_derivative p_work, void *p_context,
                                                          double *p_out, size_t p_design_count);
    /// Evaluates a field at independent (GC, reference nodes, load values). Output is GC-sized for force,
    /// or [N,3] for displacement. A non-NULL graph output retains operations for subsequent backward calls.
    ///
    /// @param[in] p_model Native model handle used for this operation.
    /// @param[in] p_field Assembly field to evaluate.
    /// @param[in] p_gc Independent generalized coordinates.
    /// @param[in] p_nodes Nodal coordinates in mesh order.
    /// @param[in] p_loads Load parameters in native assembly order.
    /// @param[out] p_out Caller-provided output buffer.
    /// @param[in] p_count Number of doubles in the field output buffer.
    /// @param[out] p_graph Optional destination for the retained graph. Release it with torchfea_graph_free().
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_assembly_field(const torchfea_model *p_model,
                                                         torchfea_field p_field, torchfea_array p_gc,
                                                         torchfea_array p_nodes, torchfea_array p_loads,
                                                         double *p_out, size_t p_count,
                                                         torchfea_graph **p_graph);
    /// Differentiates an assembly field with the upstream gradient. Optional output buffers match the
    /// lengths of GC, nodes and loads passed to assembly_field, respectively.
    ///
    /// @param[in] p_graph Graph retaining the native field evaluation.
    /// @param[in] p_seed Upstream derivative of the objective.
    /// @param[out] p_gc Optional gradient buffer matching the generalized coordinate input of torchfea_assembly_field().
    /// @param[out] p_nodes Optional gradient buffer matching the nodal coordinate input of torchfea_assembly_field().
    /// @param[out] p_loads Optional gradient buffer matching the load parameter input of torchfea_assembly_field().
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_library_error().
    TORCHFEA_API torchfea_status torchfea_graph_backward(const torchfea_graph *p_graph, torchfea_array p_seed,
                                                   double *p_gc, double *p_nodes, double *p_loads);
    /// Releases storage owned by a dependency graph.
    ///
    /// @param[in] p_graph Owned graph to release.
    TORCHFEA_API void torchfea_graph_free(torchfea_graph *p_graph);

    /* Tagged arguments for tensor-valued domain methods. Strings are UTF-8 byte spans.
       Lists and tuples point to count values; dictionaries to count key/value pairs
       (2*count consecutive values). Tensor and object pointers are borrowed handles.
       An output owns its entire tree until torchfea_value_free. */
    typedef enum torchfea_value_kind {
        TORCHFEA_NONE, TORCHFEA_BOOL, TORCHFEA_INTEGER, TORCHFEA_REAL, TORCHFEA_STRING,
        TORCHFEA_TENSOR, TORCHFEA_LIST, TORCHFEA_TUPLE, TORCHFEA_DICT, TORCHFEA_OBJECT
    } torchfea_value_kind;
    typedef struct torchfea_value {
        int32_t kind;
        int64_t integer;
        double real;
        const void *data;
        size_t count;
    } torchfea_value;
    typedef struct torchfea_value_result torchfea_value_result;
    /// Inspect a result; all pointers in this value are borrowed until the result is freed.
    TORCHFEA_API const torchfea_value *torchfea_value_view(const torchfea_value_result *result);
    /// Releases the returned value tree, including all borrowed child views.
    TORCHFEA_API void torchfea_value_free(torchfea_value_result *result);
    /// Retains one tensor reference including its autograd history. Release with torchfea_tensor_free.
    TORCHFEA_API void *torchfea_tensor_retain(const void *tensor);
    /// Releases an owned tensor reference. Accepts NULL.
    TORCHFEA_API void torchfea_tensor_free(void *tensor);
    /// Retains one editable object independently of the result that returned it.
    TORCHFEA_API void *torchfea_object_retain(const void *object);
    /// Releases one owned editable object reference. Accepts NULL.
    TORCHFEA_API void torchfea_object_free(void *object);
    /// Returns the native class name, borrowed for the lifetime of the object.
    TORCHFEA_API const char *torchfea_object_type(const void *object);
    /// Exchange tensor storage with DLPack clients; import consumes the DLManagedTensor on success.
    TORCHFEA_API torchfea_status torchfea_tensor_from_dlpack(void *managed, void **tensor);
    /// Exports a DLManagedTensor whose deleter must be invoked by the consumer.
    TORCHFEA_API torchfea_status torchfea_tensor_to_dlpack(const void *tensor, void **managed);
    /// Synchronous callbacks for constitutive laws, saved Jacobian factors and host archive values.
    /// Return nonzero on success and transfer an owned result created with torchfea_value_copy.
    typedef int (*torchfea_host_callback)(void *context, int operation, const torchfea_value *input, torchfea_value_result **output);
    typedef struct torchfea_call {
        const torchfea_value *arguments;
        size_t count;
        torchfea_host_callback callback;
        void *context;
    } torchfea_call;
    enum { TORCHFEA_SOLVE_TANGENT = 0, TORCHFEA_NEXT_JACOBIAN_STEP = 1, TORCHFEA_EVALUATE_MATERIAL = 2, TORCHFEA_EVALUATE_SOLID = 3,
           TORCHFEA_RECORD_DESCRIBE = 4, TORCHFEA_RECORD_FIELDS = 5, TORCHFEA_RECORD_BUILD = 6,
           TORCHFEA_RECORD_SOURCE = 7, TORCHFEA_RECORD_VALUE = 8 };
    /* Archive traversal uses caller-owned integer slots. Slot zero is the root.
       DESCRIBE(slot, root) returns (tag, payload, child_slots). For model objects the payload
       is (available_names, application_selection, application_exclusions). For Tensor it is a
       tensor handle. Containers use child_slots. "$ready" carries an already converted slot.
       FIELDS(slot, names) returns (field_slots, already_converted).
       BUILD(slot, tag, names, child_slots, tensor_or_none) returns the constructed slot.
       A child slot of -1 requests the historical (None, "NoneType") placeholder.

       Document SOURCE(slot) returns (kind, payload). "json" carries scalar JSON text,
       "array" carries (buffer_index, dtype, shape), "map" carries (key_slot, value_slot)
       pairs, and "list"/"tuple" carry child slots. "scalar" wraps one array slot.
       "object_items" carries (shape, flat_slots), "objects" carries (shape, nested_slot),
       "float" carries nan/inf/-inf text, and "external" carries (class_name, repr).
       VALUE(kind, payload) returns a constructed slot; map entries arrive as alternating
       key and value slots. The external and objects forms are used only for hashing. */
    /// Copies a borrowed argument tree into an owned result suitable for returning from a callback.
    TORCHFEA_API torchfea_status torchfea_value_copy(const torchfea_value *value, torchfea_value_result **output);
    /* Each method takes the arguments in its signature below; class methods take the receiver first. */
    /// Encodes the root host value (slot zero) as a portable UTF-8 document, using RECORD_SOURCE callbacks.
    TORCHFEA_API torchfea_status torchfea_archive_encode_document(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Decodes a UTF-8 document and returns the host value slot produced by RECORD_VALUE callbacks.
    TORCHFEA_API torchfea_status torchfea_archive_decode_document(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Maps archive keys backed by native storage to their member names.
    /// @param[in] p_call Base-first archive class tag.
    /// @param[out] p_output Owned key mapping, released with torchfea_value_free. Empty names denote obsolete references.
    /// @return Status of the schema lookup.
    TORCHFEA_API torchfea_status torchfea_archive_native_members(const torchfea_call *p_call, torchfea_value_result **p_output);

    /// Returns (record fields, persistent fields, locally bound native properties) for a base-first class tag,
    /// available names, and optional application selection and exclusion lists.
    TORCHFEA_API torchfea_status torchfea_archive_fields(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Traverses a tagged model record using synchronous host accessors. Arguments are reading, full precision,
    /// and whether to apply the base codec at the root. The returned integer identifies the built host value.
    TORCHFEA_API torchfea_status torchfea_archive_traverse(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// adjoint_load_views(Tensor[] parameters, Tensor like) -> (Tensor, Tensor[])
    TORCHFEA_API torchfea_status torchfea_static_solver_adjoint_load_views(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// archived_nodes(int id) -> Tensor
    TORCHFEA_API torchfea_status torchfea_assembly_archived_nodes(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// assembly_field(int model, bool force, Tensor gc, Tensor nodes, Tensor loads) -> Tensor
    TORCHFEA_API torchfea_status torchfea_assembly_evaluate_tensor_field(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// cell_coefficients(Tensor value, int dimension) -> Tensor[]
    TORCHFEA_API torchfea_status torchfea_element_cell_coefficients(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// cell_data(Tensor like, str type) -> (Tensor, Tensor, Tensor, Tensor[])
    TORCHFEA_API torchfea_status torchfea_element_cell_data(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// cell_indices(Tensor cells) -> (Tensor, Tensor, Tensor)
    TORCHFEA_API torchfea_status torchfea_element_cell_indices(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// cell_interpolate(Tensor local, Tensor[] shapes) -> (Tensor, Tensor, Tensor)
    TORCHFEA_API torchfea_status torchfea_element_cell_interpolate(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// collect_entries(Tensor[][] blocks, int[] dof_counts) -> Tensor[]
    TORCHFEA_API torchfea_status torchfea_element_collect_entries(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// condition_coordinate(DefinitionFields self, Tensor[] rgc) -> (int, Tensor)
    TORCHFEA_API torchfea_status torchfea_condition_modify_coordinate(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// condition_masks(DefinitionFields self, Tensor[] masks) -> ()
    TORCHFEA_API torchfea_status torchfea_condition_modify_masks(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// conjugate_gradient(Tensor matrix, Tensor rhs, Tensor initial, float tol, int max_iter) -> Tensor
    TORCHFEA_API torchfea_status torchfea_sparse_solver_conjugate_gradient(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// couple_dofs(DefinitionFields self, int[] offsets, bool input) -> Tensor
    TORCHFEA_API torchfea_status torchfea_couple_get_dofs(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// couple_response(DefinitionFields self, int[] offsets, Tensor[] rgc, Tensor residual, Tensor? indices, Tensor? values, bool force_only) -> Any
    TORCHFEA_API torchfea_status torchfea_couple_modify_response(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// critical_timestep(float safety_factor) -> float
    TORCHFEA_API torchfea_status torchfea_dynamic_solver_critical_timestep(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// deformation_gradient(Tensor displacement, Tensor cells, Tensor gradients) -> Tensor
    TORCHFEA_API torchfea_status torchfea_element_deformation_gradient(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// disabled_instances(int id) -> str[]
    TORCHFEA_API torchfea_status torchfea_assembly_disabled_instances(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// display_faces(Tensor cells, bool perimeter) -> Tensor
    TORCHFEA_API torchfea_status torchfea_element_display_faces(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// element_data(int id, str type) -> (Tensor, Tensor, Tensor, str[], str[], Tensor[], int[], Tensor[])
    TORCHFEA_API torchfea_status torchfea_assembly_element_data(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Attaches the native equilibrium adjoint to the converged coordinates (snapshot, GC, nodes, loads).
    TORCHFEA_API torchfea_status torchfea_static_solver_equilibrium(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns whether this build includes the PARDISO sparse factorization.
    TORCHFEA_API bool torchfea_pardiso_lu_available(void);
    /// explicit_dynamics(int id, Tensor gc, Tensor velocity, Tensor inverse, float step, float end, float storage, float next) -> (Tensor[], Tensor[], Tensor[], float[], float)
    TORCHFEA_API torchfea_status torchfea_dynamic_solver_explicit_dynamics(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// exterior_faces(Tensor cells, str type) -> Tensor[]
    TORCHFEA_API torchfea_status torchfea_element_exterior_faces(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// get_jacobian(int model, Tensor gc, int[] columns) -> Tensor
    TORCHFEA_API torchfea_status torchfea_static_solver_get_jacobian(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// get_jacobian.factorized(int model, Tensor gc, int[] columns) -> Tensor
    TORCHFEA_API torchfea_status torchfea_static_solver_get_jacobian_factorized(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// get_jacobian_sensitivity_multistep(Tensor objective, Tensor design, int steps) -> Tensor
    TORCHFEA_API torchfea_status torchfea_static_solver_get_jacobian_sensitivity_multistep(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// get_sensitivity(int model, int design_model, Tensor gc, Tensor design, Tensor objective, Tensor nodes, Tensor loads) -> Tensor
    TORCHFEA_API torchfea_status torchfea_static_solver_tensor_sensitivity(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// get_stiffness_matrix(int model, Tensor gc) -> (Tensor, Tensor, Tensor)
    TORCHFEA_API torchfea_status torchfea_static_solver_get_stiffness_matrix(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// global_response(Tensor force, Tensor? tangent, Tensor? rotation, Tensor scatter, int count) -> Tensor[]
    TORCHFEA_API torchfea_status torchfea_element_global_response(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// implicit_dynamics(int snapshot, Tensor gc, Tensor velocity, Tensor mass_indices, Tensor mass_values, float step, float end, float beta, float gamma, int iterations, float tolerance, Tensor? assembly_gc=None) -> (Tensor[], Tensor[], Tensor[], float[])
    TORCHFEA_API torchfea_status torchfea_dynamic_solver_implicit_dynamics(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// incremental_energy(Tensor potential, Tensor current, Tensor predictor, Tensor indices, Tensor values, float step, float beta) -> Tensor
    TORCHFEA_API torchfea_status torchfea_dynamic_solver_incremental_energy(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// incremental_stiffness(Tensor residual, Tensor indices, Tensor values, Tensor delta, Tensor mass_indices, Tensor mass_values, float step, float beta) -> (Tensor, Tensor, Tensor)
    TORCHFEA_API torchfea_status torchfea_dynamic_solver_incremental_stiffness(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// initialize_condition(DefinitionFields self, AssemblyDefinition assembly) -> ()
    TORCHFEA_API torchfea_status torchfea_condition_initialize(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// initialize_load_definition(DefinitionFields self, AssemblyDefinition assembly) -> ()
    TORCHFEA_API torchfea_status torchfea_load_initialize(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// integrate_field(Tensor weights, Tensor? field) -> Tensor
    TORCHFEA_API torchfea_status torchfea_element_integrate_field(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// inverse_lumped_mass(Tensor gc, Tensor indices, Tensor values) -> Tensor
    TORCHFEA_API torchfea_status torchfea_dynamic_solver_inverse_lumped_mass(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// inverse_quaternion(Tensor quaternion) -> Tensor
    TORCHFEA_API torchfea_status torchfea_rotation_inverse_quaternion(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// isotropic_constitutive(Tensor F, Tensor[] parameters, int law, Tensor? J=None, Tensor? invF=None) -> (Tensor, Tensor)
    TORCHFEA_API torchfea_status torchfea_material_isotropic_constitutive(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// isotropic_energy(Tensor F, Tensor[] parameters, int law, Tensor? J=None) -> Tensor
    TORCHFEA_API torchfea_status torchfea_material_isotropic_energy(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// kinetic_energy(Tensor motion, Tensor indices, Tensor values) -> Tensor
    TORCHFEA_API torchfea_status torchfea_dynamic_solver_kinetic_energy(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// lame_parameters(Tensor young, Tensor poisson) -> (Tensor, Tensor)
    TORCHFEA_API torchfea_status torchfea_material_lame_parameters(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// linear_elastic_constitutive(Tensor F, Tensor lame_lambda, Tensor mu) -> (Tensor, Tensor)
    TORCHFEA_API torchfea_status torchfea_material_linear_elastic_constitutive(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// linear_elastic_energy(Tensor F, Tensor lame_lambda, Tensor mu) -> Tensor
    TORCHFEA_API torchfea_status torchfea_material_linear_elastic_energy(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// load_definition_response(DefinitionFields self, AssemblyDefinition assembly, Tensor[] fields, int order) -> Tensor[]
    TORCHFEA_API torchfea_status torchfea_load_response(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// local_displacement(Tensor displacement, Tensor? rotation) -> Tensor
    TORCHFEA_API torchfea_status torchfea_element_local_displacement(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// mark_components(Tensor(a!) mask, Tensor? rows, int[]? axes, bool enabled) -> ()
    TORCHFEA_API torchfea_status torchfea_condition_mark_components(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Evaluates a block's material laws (names, optional element selections, deformation gradient, energy flag).
    /// The material callback receives (material name, tensor list) and returns energy or (stress, tangent).
    TORCHFEA_API torchfea_status torchfea_element_material_response(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Assembles indexed force and tangent (displacement, rotation, force-only, gradients, weighted gradients,
    /// scatter, force indices, matrix indices). The solid callback maps local displacement to (stress, tangent).
    TORCHFEA_API torchfea_status torchfea_element_solid_stiffness(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// material_invariants(Tensor gradient) -> Tensor[]
    TORCHFEA_API torchfea_status torchfea_material_material_invariants(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// material_rows(Tensor input, int count, str name) -> Tensor
    TORCHFEA_API torchfea_status torchfea_element_material_rows(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// merge_surface_cells(Tensor[] cells) -> Tensor[]
    TORCHFEA_API torchfea_status torchfea_element_merge_surface_cells(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// named_load_jacobian(int model, Tensor gc, str[]? names) -> Dict(str, Tensor)
    TORCHFEA_API torchfea_status torchfea_static_solver_named_load_jacobian(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// neo_constitutive(Tensor F, Tensor mu, Tensor kappa, bool logarithmic, Tensor? J=None, Tensor? Jneg=None, Tensor? invF=None, Tensor? I1=None) -> (Tensor, Tensor)
    TORCHFEA_API torchfea_status torchfea_material_neo_constitutive(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// neo_energy(Tensor F, Tensor mu, Tensor kappa, bool logarithmic) -> Tensor
    TORCHFEA_API torchfea_status torchfea_material_neo_energy(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// newmark_update(Tensor current, Tensor previous, Tensor velocity, Tensor acceleration, float step, float beta, float gamma) -> (Tensor, Tensor)
    TORCHFEA_API torchfea_status torchfea_dynamic_solver_newmark_update(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// node_sets(int id) -> (str[], Tensor[])
    TORCHFEA_API torchfea_status torchfea_assembly_node_sets(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// normalize_quaternion(Tensor q) -> Tensor
    TORCHFEA_API torchfea_status torchfea_rotation_normalize_quaternion(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// part_energy(Tensor like, Tensor[] terms) -> Tensor
    TORCHFEA_API torchfea_status torchfea_part_energy(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// placed_nodes(Tensor nodes, Tensor? rotation, Tensor? translation) -> Tensor
    TORCHFEA_API torchfea_status torchfea_instance_placed_nodes(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// placed_tables(int id) -> (str[], int[], int[], str[], str[], Tensor[])
    TORCHFEA_API torchfea_status torchfea_assembly_placed_tables(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// potential_energy(int model, Tensor gc, Tensor nodes, Tensor loads) -> Tensor
    TORCHFEA_API torchfea_status torchfea_assembly_potential_energy(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// quadratic_mesh(Tensor nodes, str[] types, Tensor[] cells, Tensor[] sets) -> (Tensor, str[], Tensor[], Tensor, Tensor[])
    TORCHFEA_API torchfea_status torchfea_element_quadratic_mesh(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// quadrature_positions(Tensor nodes, Tensor cells, Tensor shapes) -> Tensor
    TORCHFEA_API torchfea_status torchfea_element_quadrature_positions(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// quaternion_as_euler(Tensor q, bool degrees) -> Tensor
    TORCHFEA_API torchfea_status torchfea_rotation_quaternion_as_euler(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// quaternion_as_matrix(Tensor q) -> Tensor
    TORCHFEA_API torchfea_status torchfea_rotation_quaternion_as_matrix(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// quaternion_as_rotvec(Tensor q) -> Tensor
    TORCHFEA_API torchfea_status torchfea_rotation_quaternion_as_rotvec(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// quaternion_from_euler(Tensor angles, bool degrees) -> Tensor
    TORCHFEA_API torchfea_status torchfea_rotation_quaternion_from_euler(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// quaternion_from_matrix(Tensor r) -> Tensor
    TORCHFEA_API torchfea_status torchfea_rotation_quaternion_from_matrix(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// quaternion_from_rotvec(Tensor z) -> Tensor
    TORCHFEA_API torchfea_status torchfea_rotation_quaternion_from_rotvec(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// quaternion_product(Tensor left, Tensor right) -> Tensor
    TORCHFEA_API torchfea_status torchfea_rotation_quaternion_product(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// reduced_coordinates(int model, Tensor[] fields) -> Tensor
    TORCHFEA_API torchfea_status torchfea_assembly_reduced_coordinates(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// reduced_mass(int id, Tensor indices, Tensor values) -> (Tensor, Tensor)
    TORCHFEA_API torchfea_status torchfea_assembly_reduced_mass(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// redundant_coordinates(int model, Tensor gc, Tensor nodes) -> Tensor[]
    TORCHFEA_API torchfea_status torchfea_assembly_redundant_coordinates(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// rotate_vectors(Tensor quaternion, Tensor vectors) -> Tensor
    TORCHFEA_API torchfea_status torchfea_rotation_rotate_vectors(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// rotation_derivatives(Tensor z) -> (Tensor, Tensor, Tensor)
    TORCHFEA_API torchfea_status torchfea_rotation_rotation_derivatives(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// scale_load(Tensor[] fields, DefinitionFields load) -> Tensor[]
    TORCHFEA_API torchfea_status torchfea_load_scale(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// select_faces(Tensor cells, Tensor labels, Tensor selection, str type, int side) -> Tensor
    TORCHFEA_API torchfea_status torchfea_element_select_faces(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// skew_symmetric(Tensor vector) -> Tensor
    TORCHFEA_API torchfea_status torchfea_rotation_skew_symmetric(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// solid_geometry(Tensor nodes, Tensor cells, Tensor local, Tensor[] shapes, Tensor weights) -> Tensor[]
    TORCHFEA_API torchfea_status torchfea_element_solid_geometry(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// solid_mass(Tensor values, Tensor weights, Tensor density, Tensor scatter, int size, Tensor? rotation) -> Tensor
    TORCHFEA_API torchfea_status torchfea_element_solid_mass(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// solid_positions(Tensor nodes, Tensor cells, Tensor local, Tensor coefficients) -> Tensor
    TORCHFEA_API torchfea_status torchfea_element_solid_positions(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// solid_response(Tensor stress, Tensor elasticity, Tensor gradients, Tensor weighted, bool force_only) -> Tensor[]
    TORCHFEA_API torchfea_status torchfea_element_solid_response(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// solid_volume(Tensor weights, Tensor? gradient) -> Tensor
    TORCHFEA_API torchfea_status torchfea_element_solid_volume(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// solve_cg(Tensor matrix, Tensor rhs, Tensor? initial, Device device, float tolerance, int max_iterations, bool preserve_dtype) -> Tensor
    TORCHFEA_API torchfea_status torchfea_sparse_solver_conjugate_gradient_with_guess(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// sum_regions(Tensor gradient, Tensor[] values, Tensor[] regions, int rank) -> Tensor
    TORCHFEA_API torchfea_status torchfea_material_sum_regions(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// surface_jacobian(Tensor nodes, Tensor cells, Tensor gradients) -> Tensor
    TORCHFEA_API torchfea_status torchfea_element_surface_jacobian(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// surface_normal(Tensor nodes, Tensor cells, Tensor gradient) -> Tensor
    TORCHFEA_API torchfea_status torchfea_element_surface_normal(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// surface_pressure(Tensor positions, Tensor[] faces, Tensor pressure, int offset, int order) -> Tensor[]
    TORCHFEA_API torchfea_status torchfea_load_surface_pressure(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// with_materials(int id, str type, str[] names, str[] laws, Tensor[] rows, int[] counts, Tensor[] parameters) -> int
    TORCHFEA_API torchfea_status torchfea_assembly_with_materials(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// zero_coordinates(int id, Tensor like) -> Tensor
    TORCHFEA_API torchfea_status torchfea_assembly_zero_coordinates(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns ArrudaBoyce.mu.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_arruda_boyce_get_mu(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces ArrudaBoyce.mu.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_arruda_boyce_set_mu(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns ArrudaBoyce.N.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_arruda_boyce_get_n(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces ArrudaBoyce.N.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_arruda_boyce_set_n(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns ArrudaBoyce.kappa.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_arruda_boyce_get_kappa(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces ArrudaBoyce.kappa.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_arruda_boyce_set_kappa(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Assembly._initial_coordinates.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_assembly_get_initial_coordinates(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Assembly._initial_coordinates.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_assembly_set_initial_coordinates(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Assembly._mass_matrix_indices.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_assembly_get_mass_matrix_indices(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Assembly._mass_matrix_indices.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_assembly_set_mass_matrix_indices(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Assembly._mass_matrix_values.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_assembly_get_mass_matrix_values(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Assembly._mass_matrix_values.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_assembly_set_mass_matrix_values(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BaseElement._elems.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_get_elems(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BaseElement._elems.
    /// @param[in] p_call Call containing owner definition, set name and replacement index tensor.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_set_elems(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BaseElement._elems_index.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_get_elems_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BaseElement._elems_index.
    /// @param[in] p_call Call containing owner definition, set name and replacement index tensor.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_set_elems_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BaseElement._density.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_get_density(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BaseElement._density.
    /// @param[in] p_call Call containing owner definition, set name and replacement index tensor.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_set_density(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BaseElement.gaussian_weight.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_get_gaussian_weight(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BaseElement.gaussian_weight.
    /// @param[in] p_call Call containing owner definition, set name and replacement index tensor.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_set_gaussian_weight(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BaseElement._indices_force.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_get_indices_force(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BaseElement._indices_force.
    /// @param[in] p_call Call containing owner definition, set name and replacement index tensor.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_set_indices_force(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BaseElement._indices_matrix.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_get_indices_matrix(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BaseElement._indices_matrix.
    /// @param[in] p_call Call containing owner definition, set name and replacement index tensor.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_set_indices_matrix(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BaseElement._index_matrix_coalesce.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_get_index_matrix_coalesce(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BaseElement._index_matrix_coalesce.
    /// @param[in] p_call Call containing owner definition, set name and replacement index tensor.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_set_index_matrix_coalesce(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BaseElement.materials.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_get_materials(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BaseElement.materials.
    /// @param[in] p_call Call containing owner definition, set name and replacement index tensor.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_set_materials(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BaseLoad._parameter_storage.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_load_get_parameter_storage(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Reads a scalar pressure or the current vector of load components.
    /// @param[in] p_call Load definition handle.
    /// @param[out] p_output Owned CPU tensor result, released with torchfea_value_free.
    /// @return Status of the read.
    TORCHFEA_API torchfea_status torchfea_base_load_get_parameters(const torchfea_call *p_call, torchfea_value_result **p_output);

    /// Sets the prescribed load parameters, retaining the input tensor's gradient history.
    /// @param[in] p_call Load definition followed by the new scalar or vector.
    /// @param[out] p_output Owned empty result, released with torchfea_value_free.
    /// @return Status of validation and assignment.
    TORCHFEA_API torchfea_status torchfea_base_load_set_parameters(const torchfea_call *p_call, torchfea_value_result **p_output);

    /// Replaces BaseLoad._parameter_storage.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_load_set_parameter_storage(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BaseLoad._indices_force.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_load_get_indices_force(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BaseLoad._indices_force.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_load_set_indices_force(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BaseLoad._indices_matrix.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_load_get_indices_matrix(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BaseLoad._indices_matrix.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_load_set_indices_matrix(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BaseLoad._index_matrix_coalesce.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_load_get_index_matrix_coalesce(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BaseLoad._index_matrix_coalesce.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_load_set_index_matrix_coalesce(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BaseObj.enabled.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_obj_get_enabled(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BaseObj.enabled.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_obj_set_enabled(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BaseObj._index_start.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_obj_get_index_start(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BaseObj._index_start.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_obj_set_index_start(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BaseObj._RGC_requirements.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_obj_get_rgc_requirements(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BaseObj._RGC_requirements.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_obj_set_rgc_requirements(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BaseObj._RGC_index.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_obj_get_rgc_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BaseObj._RGC_index.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_obj_set_rgc_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BodyForce._instance_name.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_body_force_get_instance_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BodyForce._instance_name.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_body_force_set_instance_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BodyForce._element_name.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_body_force_get_element_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BodyForce._element_name.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_body_force_set_element_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BodyForce._pdU_indices.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_body_force_get_pd_u_indices(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BodyForce._pdU_indices.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_body_force_set_pd_u_indices(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BodyForce._pdU_values.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_body_force_get_pd_u_values(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BodyForce._pdU_values.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_body_force_set_pd_u_values(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BodyForce._instance_RGC_index.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_body_force_get_instance_rgc_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BodyForce._instance_RGC_index.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_body_force_set_instance_rgc_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns BodyForce._element.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_body_force_get_element(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces BodyForce._element.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_body_force_set_element(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Boundary_Condition.instance_name.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_boundary_condition_get_instance_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Boundary_Condition.instance_name.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_boundary_condition_set_instance_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Boundary_Condition.indexDoF.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_boundary_condition_get_index_do_f(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Boundary_Condition.indexDoF.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_boundary_condition_set_index_do_f(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Boundary_Condition.set_nodes_name.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_boundary_condition_get_set_nodes_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Boundary_Condition.set_nodes_name.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_boundary_condition_set_set_nodes_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Boundary_Condition._constraint_index.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_boundary_condition_get_constraint_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Boundary_Condition._constraint_index.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_boundary_condition_set_constraint_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Boundary_Condition.index_nodes.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_boundary_condition_get_index_nodes(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Boundary_Condition.index_nodes.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_boundary_condition_set_index_nodes(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Boundary_Condition_RP.rp_name.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_boundary_condition_rp_get_rp_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Boundary_Condition_RP.rp_name.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_boundary_condition_rp_set_rp_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Boundary_Condition_RP.indexDoF.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_boundary_condition_rp_get_index_do_f(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Boundary_Condition_RP.indexDoF.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_boundary_condition_rp_set_index_do_f(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Boundary_Condition_RP._constraint_index.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_boundary_condition_rp_get_constraint_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Boundary_Condition_RP._constraint_index.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_boundary_condition_rp_set_constraint_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Concentrate_Force.rp_name.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_concentrate_force_get_rp_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Concentrate_Force.rp_name.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_concentrate_force_set_rp_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Concentrate_Force.rp_index.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_concentrate_force_get_rp_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Concentrate_Force.rp_index.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_concentrate_force_set_rp_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns ContinuousLoad._continuation_factor.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_continuous_load_get_continuation_factor(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces ContinuousLoad._continuation_factor.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_continuous_load_set_continuation_factor(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Couple.rp_name.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_couple_get_rp_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Couple.rp_name.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_couple_set_rp_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Couple.instance_name.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_couple_get_instance_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Couple.instance_name.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_couple_set_instance_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Couple.set_nodes_name.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_couple_get_set_nodes_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Couple.set_nodes_name.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_couple_set_set_nodes_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Couple._couple_index.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_couple_get_couple_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Couple._couple_index.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_couple_set_couple_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Couple._rp_index.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_couple_get_rp_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Couple._rp_index.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_couple_set_rp_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Couple._indexNodes.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_couple_get_index_nodes(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Couple._indexNodes.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_couple_set_index_nodes(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Couple._instance_RGC_index.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_couple_get_instance_rgc_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Couple._instance_RGC_index.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_couple_set_instance_rgc_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Couple._node_lookup.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_couple_get_node_lookup(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Couple._node_lookup.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_couple_set_node_lookup(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Couple._ref_location.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_couple_get_ref_location(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Couple._ref_location.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_couple_set_ref_location(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns DynamicExplicitSolver._time_end.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_explicit_solver_get_time_end(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces DynamicExplicitSolver._time_end.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_explicit_solver_set_time_end(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns DynamicExplicitSolver._time_per_storage.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_explicit_solver_get_time_per_storage(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces DynamicExplicitSolver._time_per_storage.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_explicit_solver_set_time_per_storage(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns DynamicExplicitSolver._next_storage_time.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_explicit_solver_get_next_storage_time(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces DynamicExplicitSolver._next_storage_time.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_explicit_solver_set_next_storage_time(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns DynamicExplicitSolver._deltaT.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_explicit_solver_get_delta_t(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces DynamicExplicitSolver._deltaT.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_explicit_solver_set_delta_t(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns DynamicExplicitSolver.GC.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_explicit_solver_get_gc(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces DynamicExplicitSolver.GC.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_explicit_solver_set_gc(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns DynamicImplicitSolver._time_end.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_implicit_solver_get_time_end(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces DynamicImplicitSolver._time_end.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_implicit_solver_set_time_end(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns DynamicImplicitSolver._deltaT.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_implicit_solver_get_delta_t(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces DynamicImplicitSolver._deltaT.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_implicit_solver_set_delta_t(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns DynamicImplicitSolver._beta.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_implicit_solver_get_beta(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces DynamicImplicitSolver._beta.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_implicit_solver_set_beta(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns DynamicImplicitSolver._gamma.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_implicit_solver_get_gamma(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces DynamicImplicitSolver._gamma.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_implicit_solver_set_gamma(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns DynamicImplicitSolver.maximum_iteration.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_implicit_solver_get_maximum_iteration(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces DynamicImplicitSolver.maximum_iteration.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_implicit_solver_set_maximum_iteration(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns DynamicImplicitSolver.tol_error.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_implicit_solver_get_tol_error(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces DynamicImplicitSolver.tol_error.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_implicit_solver_set_tol_error(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns DynamicImplicitSolver.GC.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_implicit_solver_get_gc(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces DynamicImplicitSolver.GC.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_implicit_solver_set_gc(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Element_3D._dNW.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_element_3_d_get_d_nw(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Element_3D._dNW.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_element_3_d_set_d_nw(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Element_3D.shape_function_d0_gaussian.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_element_3_d_get_shape_function_d0_gaussian(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Element_3D.shape_function_d0_gaussian.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_element_3_d_set_shape_function_d0_gaussian(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Element_3D.shape_function_d1_gaussian.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_element_3_d_get_shape_function_d1_gaussian(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Element_3D.shape_function_d1_gaussian.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_element_3_d_set_shape_function_d1_gaussian(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Element_3D.shape_function_d2_gaussian.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_element_3_d_get_shape_function_d2_gaussian(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Element_3D.shape_function_d2_gaussian.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_element_3_d_set_shape_function_d2_gaussian(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Gent.mu.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_gent_get_mu(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Gent.mu.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_gent_set_mu(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Gent.Jm.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_gent_get_jm(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Gent.Jm.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_gent_set_jm(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Gent.kappa.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_gent_get_kappa(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Gent.kappa.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_gent_set_kappa(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Instance.part_name.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_instance_get_part_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Instance.part_name.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_instance_set_part_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Instance._translation.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_instance_get_translation(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Instance._translation.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_instance_set_translation(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Instance._rotation.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_instance_get_rotation(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Instance._rotation.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_instance_set_rotation(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Instance.rotation_matrix.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_instance_get_rotation_matrix(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Instance.rotation_matrix.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_instance_set_rotation_matrix(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Instance.part.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_instance_get_part(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Instance.part.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_instance_set_part(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns LinearElastic.E.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_linear_elastic_get_e(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces LinearElastic.E.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_linear_elastic_set_e(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns LinearElastic.nu.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_linear_elastic_get_nu(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces LinearElastic.nu.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_linear_elastic_set_nu(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns LinearElastic.lambda_.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_linear_elastic_get_lambda(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces LinearElastic.lambda_.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_linear_elastic_set_lambda(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns LinearElastic.mu.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_linear_elastic_get_mu(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces LinearElastic.mu.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_linear_elastic_set_mu(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Materials_Base.type.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_materials_base_get_type(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Materials_Base.type.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_materials_base_set_type(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Moment.rp_name.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_moment_get_rp_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Moment.rp_name.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_moment_set_rp_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Moment.rp_index.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_moment_get_rp_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Moment.rp_index.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_moment_set_rp_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns MooneyRivlin.c10.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_mooney_rivlin_get_c10(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces MooneyRivlin.c10.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_mooney_rivlin_set_c10(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns MooneyRivlin.c01.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_mooney_rivlin_get_c01(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces MooneyRivlin.c01.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_mooney_rivlin_set_c01(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns MooneyRivlin.kappa.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_mooney_rivlin_get_kappa(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces MooneyRivlin.kappa.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_mooney_rivlin_set_kappa(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns NeoHookean._mu.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_neo_hookean_get_mu(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces NeoHookean._mu.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_neo_hookean_set_mu(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns NeoHookean._kappa.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_neo_hookean_get_kappa(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces NeoHookean._kappa.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_neo_hookean_set_kappa(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Ogden.mu.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_ogden_get_mu(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Ogden.mu.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_ogden_set_mu(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Ogden.alpha.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_ogden_get_alpha(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Ogden.alpha.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_ogden_set_alpha(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Ogden.kappa.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_ogden_get_kappa(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Ogden.kappa.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_ogden_set_kappa(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Part.nodes.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_get_nodes(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Part.nodes.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_set_nodes(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Part.exterior_surface.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_get_exterior_surface(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Part.exterior_surface.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_set_exterior_surface(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Part.mass_matrix_indices.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_get_mass_matrix_indices(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Part.mass_matrix_indices.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_set_mass_matrix_indices(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Part.mass_matrix_values.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_get_mass_matrix_values(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Part.mass_matrix_values.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_set_mass_matrix_values(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Part.mid_pt_idxmap_torch.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_get_mid_pt_idxmap_torch(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Part.mid_pt_idxmap_torch.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_set_mid_pt_idxmap_torch(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Part.surfaces.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_get_surfaces(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Part.surfaces.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_set_surfaces(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Part.elems.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_get_elems(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Part.elems.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_set_elems(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Pressure.instance_name.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_pressure_get_instance_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Pressure.instance_name.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_pressure_set_instance_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Pressure.surface_set.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_pressure_get_surface_set(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Pressure.surface_set.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_pressure_set_surface_set(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Pressure._load_index.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_pressure_get_load_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Pressure._load_index.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_pressure_set_load_index(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns StaticImplicitSolver.maximum_iteration.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_static_implicit_solver_get_maximum_iteration(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces StaticImplicitSolver.maximum_iteration.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_static_implicit_solver_set_maximum_iteration(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns StaticImplicitSolver.tol_error.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_static_implicit_solver_get_tol_error(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces StaticImplicitSolver.tol_error.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_static_implicit_solver_set_tol_error(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns StaticImplicitSolver.initial_increment.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_static_implicit_solver_get_initial_increment(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces StaticImplicitSolver.initial_increment.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_static_implicit_solver_set_initial_increment(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns StaticImplicitSolver.maximum_increment.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_static_implicit_solver_get_maximum_increment(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces StaticImplicitSolver.maximum_increment.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_static_implicit_solver_set_maximum_increment(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns StaticImplicitSolver.minimum_increment.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_static_implicit_solver_get_minimum_increment(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces StaticImplicitSolver.minimum_increment.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_static_implicit_solver_set_minimum_increment(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns StaticImplicitSolver.maximum_cutbacks.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_static_implicit_solver_get_maximum_cutbacks(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces StaticImplicitSolver.maximum_cutbacks.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_static_implicit_solver_set_maximum_cutbacks(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns StaticImplicitSolver.cutback_factor.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_static_implicit_solver_get_cutback_factor(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces StaticImplicitSolver.cutback_factor.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_static_implicit_solver_set_cutback_factor(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns StaticImplicitSolver.growth_factor.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_static_implicit_solver_get_growth_factor(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces StaticImplicitSolver.growth_factor.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_static_implicit_solver_set_growth_factor(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns StaticImplicitSolver.device.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_static_implicit_solver_get_device(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces StaticImplicitSolver.device.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_static_implicit_solver_set_device(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Yeoh.c1.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_yeoh_get_c1(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Yeoh.c1.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_yeoh_set_c1(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Yeoh.c2.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_yeoh_get_c2(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Yeoh.c2.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_yeoh_set_c2(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Yeoh.c3.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_yeoh_get_c3(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Yeoh.c3.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_yeoh_set_c3(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Yeoh.kappa.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_yeoh_get_kappa(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces Yeoh.kappa.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_yeoh_set_kappa(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns _Surfaces._initialized.
    /// @param[in] p_call Call containing owner definition.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_surfaces_get_initialized(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces _Surfaces._initialized.
    /// @param[in] p_call Call containing owner definition, then the boolean initialization flag.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_surfaces_set_initialized(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns ReferencePoint.node.
    /// @param[in] p_call Call containing owning DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_reference_point_get_node(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces ReferencePoint.node.
    /// @param[in] p_call Call containing owning DefinitionFields, then the replacement value.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_reference_point_set_node(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Assembly.parts.
    /// @param[in] p_call Call containing AssemblyDefinition.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_assembly_get_parts(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Assembly.instances.
    /// @param[in] p_call Call containing AssemblyDefinition.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_assembly_get_instances(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Assembly.loads.
    /// @param[in] p_call Call containing AssemblyDefinition.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_assembly_get_loads(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Assembly.boundaries.
    /// @param[in] p_call Call containing AssemblyDefinition.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_assembly_get_boundaries(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Assembly.constraints.
    /// @param[in] p_call Call containing AssemblyDefinition.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_assembly_get_constraints(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns Assembly.reference_points.
    /// @param[in] p_call Call containing AssemblyDefinition.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_assembly_get_reference_points(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Reads the set_nodes collection on part.
    /// @param[in] p_call Call containing owner definition, then the set name.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_get_node_set(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Edits the set_nodes collection on part.
    /// @param[in] p_call Call containing owner definition, set name and replacement index tensor.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_set_node_set(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Reads the set_nodes collection on part.
    /// @param[in] p_call Call containing owner definition, set name and replacement index tensor.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_list_node_set_names(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Edits the set_nodes collection on part.
    /// @param[in] p_call Call containing owner definition, then the set name.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_erase_node_set(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Edits the set_nodes collection on part.
    /// @param[in] p_call Call containing owner definition, then a dictionary mapping names to CPU index tensors.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_replace_set_nodes(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Reads the set_elements collection on part.
    /// @param[in] p_call Call containing owner definition, then the set name.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_get_element_set(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Edits the set_elements collection on part.
    /// @param[in] p_call Call containing owner definition, set name and replacement index tensor.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_set_element_set(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Reads the set_elements collection on part.
    /// @param[in] p_call Call containing owner definition, set name and replacement index tensor.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_list_element_set_names(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Edits the set_elements collection on part.
    /// @param[in] p_call Call containing owner definition, then the set name.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_erase_element_set(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Edits the set_elements collection on part.
    /// @param[in] p_call Call containing owner definition, then a dictionary mapping names to CPU index tensors.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_replace_set_elements(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Reads the material_element_indices collection on base_element.
    /// @param[in] p_call Call containing owner definition, then the set name.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_get_material_rows(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Edits the material_element_indices collection on base_element.
    /// @param[in] p_call Call containing owner definition, set name and replacement index tensor.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_set_material_rows(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Reads the material_element_indices collection on base_element.
    /// @param[in] p_call Call containing owner definition.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_list_material_rows_names(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Edits the material_element_indices collection on base_element.
    /// @param[in] p_call Call containing owner definition, then the set name.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_erase_material_rows(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Edits the material_element_indices collection on base_element.
    /// @param[in] p_call Call containing owner definition, then a dictionary mapping names to CPU index tensors.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_replace_material_element_indices(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Accesses the oriented surface selections.
    /// @param[in] p_call Call containing owner definition.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_surfaces_list_names(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Accesses the oriented surface selections.
    /// @param[in] p_call Call containing owner definition, then the set name.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_surfaces_erase(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Accesses the oriented surface selections.
    /// @param[in] p_call Call containing owner definition.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_surfaces_get_connectivity(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces all parts using parallel lists of names and definition handles.
    /// @param[in] p_call Call containing AssemblyDefinition, list of names and matching list of DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_assembly_set_parts(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces all instances using parallel lists of names and definition handles.
    /// @param[in] p_call Call containing AssemblyDefinition, list of names and matching list of DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_assembly_set_instances(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces all loads using parallel lists of names and definition handles.
    /// @param[in] p_call Call containing AssemblyDefinition, list of names and matching list of DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_assembly_set_loads(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces all boundaries using parallel lists of names and definition handles.
    /// @param[in] p_call Call containing AssemblyDefinition, list of names and matching list of DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_assembly_set_boundaries(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces all constraints using parallel lists of names and definition handles.
    /// @param[in] p_call Call containing AssemblyDefinition, list of names and matching list of DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_assembly_set_constraints(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces all reference_points using parallel lists of names and definition handles.
    /// @param[in] p_call Call containing AssemblyDefinition, list of names and matching list of DefinitionFields.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_assembly_set_reference_points(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Updates Surfaces set connectivity data.
    /// @param[in] p_call Call containing Surfaces definition, then torchfea::SurfaceConnectivity.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_surfaces_set_connectivity(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Updates Surfaces append connectivity data.
    /// @param[in] p_call Call containing Surfaces definition, then std::string, at::Tensor.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_surfaces_append_connectivity(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Updates Surfaces set faces data.
    /// @param[in] p_call Call containing Surfaces definition, then torchfea::FaceTables.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_surfaces_replace_faces(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Reads Surfaces faces data.
    /// @param[in] p_call Call containing Surfaces definition, then std::string.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_surfaces_get_face(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Updates Surfaces set face data.
    /// @param[in] p_call Call containing Surfaces definition, then std::string, torchfea::FaceSelection.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_surfaces_set_face(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Reads Part midpoint data.
    /// @param[in] p_call Call containing Part definition, then torchfea::DefinitionFields::Edge.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_get_midpoint(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Reads Part midpoint keys data.
    /// @param[in] p_call Call containing Part definition.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_list_midpoints(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Updates Part set midpoint data.
    /// @param[in] p_call Call containing Part definition, then torchfea::DefinitionFields::Edge, std::optional<int64_t>.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_set_midpoint(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Updates Part set midpoints data.
    /// @param[in] p_call Call containing Part definition, then at::Tensor.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_replace_midpoints(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Reads Part named surface data.
    /// @param[in] p_call Call containing Part definition, then std::string.
    /// @param[out] p_output Owned result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_get_named_surface(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns the shared parameter tensors in constitutive argument order.
    /// @param[in] p_call Concrete material definition.
    /// @param[out] p_output Owned tensor list, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_materials_base_get_parameters(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes BaseObj and its inherited model fields.
    /// @param[in] p_call Definition handle.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_obj_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes BaseLoad and its inherited model fields.
    /// @param[in] p_call Definition handle.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_load_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes ContinuousLoad and its inherited model fields.
    /// @param[in] p_call Definition handle.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_continuous_load_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes BodyForce and its inherited model fields.
    /// @param[in] p_call Definition handle, instance_name, element_name, force_density.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_body_force_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes Pressure and its inherited model fields.
    /// @param[in] p_call Definition handle, instance_name, surface_set, pressure.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_pressure_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes Concentrate_Force and its inherited model fields.
    /// @param[in] p_call Definition handle, rp_name, force.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_concentrate_force_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes Moment and its inherited model fields.
    /// @param[in] p_call Definition handle, rp_name, moment.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_moment_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes Boundary_Condition and its inherited model fields.
    /// @param[in] p_call Definition handle, instance_name, set_nodes_name, indexDoF.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_boundary_condition_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes Boundary_Condition_RP and its inherited model fields.
    /// @param[in] p_call Definition handle, rp_name, indexDoF.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_boundary_condition_rp_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes Couple and its inherited model fields.
    /// @param[in] p_call Definition handle, instance_name, set_nodes_name, rp_name.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_couple_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes ReferencePoint and its inherited model fields.
    /// @param[in] p_call Definition handle, node.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_reference_point_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes Instance and its inherited model fields.
    /// @param[in] p_call Definition handle, part_name, translation, rotation.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_instance_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes _Surfaces and its inherited model fields.
    /// @param[in] p_call Definition handle.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_surfaces_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes Part and its inherited model fields.
    /// @param[in] p_call Definition handle and node coordinates.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_part_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes BaseElement and its inherited model fields.
    /// @param[in] p_call Definition handle, elems_index, elems.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_base_element_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes NeoHookean and its inherited model fields.
    /// @param[in] p_call Definition handle, mu, kappa.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_neo_hookean_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes LinearElastic and its inherited model fields.
    /// @param[in] p_call Definition handle, E, nu.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_linear_elastic_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes MooneyRivlin and its inherited model fields.
    /// @param[in] p_call Definition handle, c10, c01, kappa.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_mooney_rivlin_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes Yeoh and its inherited model fields.
    /// @param[in] p_call Definition handle, c1, c2, c3, kappa.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_yeoh_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes Gent and its inherited model fields.
    /// @param[in] p_call Definition handle, mu, Jm, kappa.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_gent_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes ArrudaBoyce and its inherited model fields.
    /// @param[in] p_call Definition handle, mu, N, kappa.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_arruda_boyce_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes Ogden and its inherited model fields.
    /// @param[in] p_call Definition handle, mu, alpha, kappa.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_ogden_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes DynamicExplicitSolver and its inherited model fields.
    /// @param[in] p_call Definition handle, time_end, time_per_storage.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_explicit_solver_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes DynamicImplicitSolver and its inherited model fields.
    /// @param[in] p_call Definition handle, maximum_iteration, deltaT, time_end, tol_error.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_dynamic_implicit_solver_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Initializes StaticImplicitSolver and its inherited model fields.
    /// @param[in] p_call Definition handle, maximum_iteration, tol_error, initial_increment, maximum_increment, minimum_increment, cutback_factor, growth_factor, maximum_cutbacks, device.
    /// @param[out] p_output Owned None result, released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_static_implicit_solver_init(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns the prescribed force_density on a BodyForce definition.
    /// @param[in] p_call Definition handle.
    /// @param[out] p_output Owned result released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_body_force_get_force_density(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Updates the prescribed force_density on a BodyForce definition.
    /// @param[in] p_call Definition handle, then a scalar, sequence or tensor.
    /// @param[out] p_output Owned result released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_body_force_set_force_density(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns the prescribed pressure on a Pressure definition.
    /// @param[in] p_call Definition handle.
    /// @param[out] p_output Owned result released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_pressure_get_pressure(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Updates the prescribed pressure on a Pressure definition.
    /// @param[in] p_call Definition handle, then a scalar, sequence or tensor.
    /// @param[out] p_output Owned result released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_pressure_set_pressure(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns the prescribed force on a Concentrate_Force definition.
    /// @param[in] p_call Definition handle.
    /// @param[out] p_output Owned result released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_concentrate_force_get_force(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Updates the prescribed force on a Concentrate_Force definition.
    /// @param[in] p_call Definition handle, then a scalar, sequence or tensor.
    /// @param[out] p_output Owned result released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_concentrate_force_set_force(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Returns the prescribed moment on a Moment definition.
    /// @param[in] p_call Definition handle.
    /// @param[out] p_output Owned result released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_moment_get_moment(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Updates the prescribed moment on a Moment definition.
    /// @param[in] p_call Definition handle, then a scalar, sequence or tensor.
    /// @param[out] p_output Owned result released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_moment_set_moment(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Sets the neo-Hookean shear modulus from a scalar or tensor.
    /// @param[in] p_call Material definition followed by the new coefficient.
    /// @param[out] p_output Owned result released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_neo_hookean_set_shear_modulus(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Sets the neo-Hookean bulk modulus from a scalar or tensor.
    /// @param[in] p_call Material definition followed by the new coefficient.
    /// @param[out] p_output Owned result released with torchfea_value_free().
    /// @return TORCHFEA_OK on success.
    TORCHFEA_API torchfea_status torchfea_neo_hookean_set_bulk_modulus(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// create(str class_name) -> DefinitionFields
    TORCHFEA_API torchfea_status torchfea_definition_fields_create(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// named_surface(DefinitionFields self, str key) -> Tensor[]
    TORCHFEA_API torchfea_status torchfea_definition_fields_named_surface(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// set_connectivity(DefinitionFields self, Dict(str, Tensor[]) cells) -> NoneType
    TORCHFEA_API torchfea_status torchfea_definition_fields_set_connectivity(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// append_connectivity(DefinitionFields self, str key, Tensor cells) -> NoneType
    TORCHFEA_API torchfea_status torchfea_definition_fields_append_connectivity(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// set_faces(DefinitionFields self, Dict(str, (Tensor, int)[]) faces) -> NoneType
    TORCHFEA_API torchfea_status torchfea_definition_fields_set_faces(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// faces(DefinitionFields self, str key) -> ((Tensor, int)[])
    TORCHFEA_API torchfea_status torchfea_definition_fields_faces(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// set_face(DefinitionFields self, str key, (Tensor, int)[] faces) -> NoneType
    TORCHFEA_API torchfea_status torchfea_definition_fields_set_face(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// set_midpoints(DefinitionFields self, Tensor rows) -> NoneType
    TORCHFEA_API torchfea_status torchfea_definition_fields_set_midpoints(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// midpoint_keys(DefinitionFields self) -> ((int, int)[])
    TORCHFEA_API torchfea_status torchfea_definition_fields_midpoint_keys(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// midpoint(DefinitionFields self, (int, int) edge) -> int?
    TORCHFEA_API torchfea_status torchfea_definition_fields_midpoint(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// set_midpoint(DefinitionFields self, (int, int) edge, int? node) -> NoneType
    TORCHFEA_API torchfea_status torchfea_definition_fields_set_midpoint(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// class_name(DefinitionFields self) -> str
    TORCHFEA_API torchfea_status torchfea_definition_fields_class_name(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// set_indices(DefinitionFields self, str name, int[] values) -> NoneType
    TORCHFEA_API torchfea_status torchfea_definition_fields_set_indices(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// names(DefinitionFields self) -> str[]
    TORCHFEA_API torchfea_status torchfea_definition_fields_names(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// get(DefinitionFields self, str name) -> Any
    TORCHFEA_API torchfea_status torchfea_definition_fields_get(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// set(DefinitionFields self, str name, Any value) -> NoneType
    TORCHFEA_API torchfea_status torchfea_definition_fields_set(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// set_tables(DefinitionFields self, str name, Dict(str, Tensor) tables) -> NoneType
    TORCHFEA_API torchfea_status torchfea_definition_fields_set_tables(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// material_contributions(DefinitionFields self) -> ((str[], Tensor?[]))
    TORCHFEA_API torchfea_status torchfea_definition_fields_material_contributions(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// merge_blocks(DefinitionFields self, str[] names) -> ((str, Tensor, Tensor))
    TORCHFEA_API torchfea_status torchfea_definition_fields_merge_blocks(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// elevate_blocks(DefinitionFields self, str[] names, str[] new_names, str[] sets) -> ((Tensor, str[], Tensor[], Tensor, Tensor[]))
    TORCHFEA_API torchfea_status torchfea_definition_fields_elevate_blocks(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// surface_cells(DefinitionFields self, Tensor[] labels, int[] sides) -> Tensor[]
    TORCHFEA_API torchfea_status torchfea_definition_fields_surface_cells(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// table_names(DefinitionFields self, str name) -> str[]
    TORCHFEA_API torchfea_status torchfea_definition_fields_table_names(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// table(DefinitionFields self, str name, str key) -> Tensor
    TORCHFEA_API torchfea_status torchfea_definition_fields_table(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// set_table(DefinitionFields self, str name, str key, Tensor rows) -> NoneType
    TORCHFEA_API torchfea_status torchfea_definition_fields_set_table(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// erase_table(DefinitionFields self, str name, str key) -> NoneType
    TORCHFEA_API torchfea_status torchfea_definition_fields_erase_table(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// children(DefinitionFields self, str name) -> DefinitionRegistry
    TORCHFEA_API torchfea_status torchfea_definition_fields_children(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// set_children(DefinitionFields self, str name, DefinitionRegistry children) -> NoneType
    TORCHFEA_API torchfea_status torchfea_definition_fields_set_children(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// copy_fields(DefinitionFields self) -> DefinitionFields
    TORCHFEA_API torchfea_status torchfea_definition_fields_copy_fields(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// identity(DefinitionFields self) -> int
    TORCHFEA_API torchfea_status torchfea_definition_fields_identity(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// create() -> DefinitionRegistry
    TORCHFEA_API torchfea_status torchfea_definition_registry_create(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// names(DefinitionRegistry self) -> str[]
    TORCHFEA_API torchfea_status torchfea_definition_registry_names(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// name_at(DefinitionRegistry self, int index) -> str
    TORCHFEA_API torchfea_status torchfea_definition_registry_name_at(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// index_of(DefinitionRegistry self, str name) -> int
    TORCHFEA_API torchfea_status torchfea_definition_registry_index_of(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// size(DefinitionRegistry self) -> int
    TORCHFEA_API torchfea_status torchfea_definition_registry_size(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// contains(DefinitionRegistry self, str name) -> bool
    TORCHFEA_API torchfea_status torchfea_definition_registry_contains(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// get(DefinitionRegistry self, str name) -> DefinitionFields
    TORCHFEA_API torchfea_status torchfea_definition_registry_get(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// add(DefinitionRegistry self, str? name, str prefix, DefinitionFields fields) -> str
    TORCHFEA_API torchfea_status torchfea_definition_registry_add(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// Replaces the registry in one commit (self, ordered names, DefinitionFields handles).
    TORCHFEA_API torchfea_status torchfea_definition_registry_replace(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// erase(DefinitionRegistry self, str name) -> bool
    TORCHFEA_API torchfea_status torchfea_definition_registry_erase(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// create() -> AssemblyDefinition
    TORCHFEA_API torchfea_status torchfea_assembly_definition_create(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// registry(AssemblyDefinition self, str kind) -> DefinitionRegistry
    TORCHFEA_API torchfea_status torchfea_assembly_definition_registry(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// resolve(AssemblyDefinition self, str kind, str name) -> str
    TORCHFEA_API torchfea_status torchfea_assembly_definition_resolve(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// compile(AssemblyDefinition self) -> int
    TORCHFEA_API torchfea_status torchfea_assembly_definition_compile(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// material_snapshot(AssemblyDefinition self, int id) -> int
    TORCHFEA_API torchfea_status torchfea_assembly_definition_material_snapshot(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// initialize_layout(AssemblyDefinition self) -> NoneType
    TORCHFEA_API torchfea_status torchfea_assembly_definition_initialize_layout(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// nodes(AssemblyDefinition self) -> Tensor
    TORCHFEA_API torchfea_status torchfea_assembly_definition_nodes(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// expand(AssemblyDefinition self, int snapshot, Tensor gc) -> Tensor[]
    TORCHFEA_API torchfea_status torchfea_assembly_definition_expand(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// reduce(AssemblyDefinition self, int snapshot, Tensor[] fields) -> Tensor
    TORCHFEA_API torchfea_status torchfea_assembly_definition_reduce(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// plan_constraints(AssemblyDefinition self, str[] names, Tensor[] reads, Tensor[] writes) -> NoneType
    TORCHFEA_API torchfea_status torchfea_assembly_definition_plan_constraints(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// constraint_names(AssemblyDefinition self) -> str[]
    TORCHFEA_API torchfea_status torchfea_assembly_definition_constraint_names(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// work_conditions(AssemblyDefinition self) -> ((Dict(str, bool?), Dict(str, bool?), Dict(str, bool?), Dict(str, bool?), Dict(str, Tensor)))
    TORCHFEA_API torchfea_status torchfea_assembly_definition_work_conditions(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// set_work_conditions(AssemblyDefinition self, (Dict(str, bool?), Dict(str, bool?), Dict(str, bool?), Dict(str, bool?), Dict(str, Tensor)) conditions) -> bool
    TORCHFEA_API torchfea_status torchfea_assembly_definition_set_work_conditions(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// offsets(AssemblyDefinition self) -> int[]
    TORCHFEA_API torchfea_status torchfea_assembly_definition_offsets(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// coordinates(AssemblyDefinition self) -> Tensor[]
    TORCHFEA_API torchfea_status torchfea_assembly_definition_coordinates(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// set_coordinates(AssemblyDefinition self, Tensor[] rgc) -> NoneType
    TORCHFEA_API torchfea_status torchfea_assembly_definition_set_coordinates(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// parameters(AssemblyDefinition self) -> Tensor
    TORCHFEA_API torchfea_status torchfea_assembly_definition_parameters(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// create(Tensor row_offsets, Tensor column_indices, Tensor values) -> PardisoLU
    TORCHFEA_API torchfea_status torchfea_pardiso_lu_create(const torchfea_call *p_call, torchfea_value_result **p_output);
    /// solve(PardisoLU self, Tensor rhs) -> Tensor
    TORCHFEA_API torchfea_status torchfea_pardiso_lu_solve(const torchfea_call *p_call, torchfea_value_result **p_output);
#ifdef __cplusplus
}
#endif
#endif
