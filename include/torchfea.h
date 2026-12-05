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
#define TORCHFEA_ABI_VERSION 2
    typedef struct torchfea_model torchfea_model;
    typedef struct torchfea_result torchfea_result;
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
        TORCHFEA_FAILURE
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
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_enable_logging(int32_t p_level, const char *p_log_path,
                                                         int32_t p_file_level);
    /// Silences native logging and closes the configured log file.
    TORCHFEA_API void torchfea_disable_logging(void);
    /// Sends a record through the configured console and file severity filters.
    /// @param[in] p_level Severity of this record.
    /// @param[in] p_name UTF-8 module name.
    /// @param[in] p_message UTF-8 message text.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_log_message(int32_t p_level, const char *p_name,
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
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_mesh_cells(const torchfea_model *p_model, const char *p_type,
                                                     const int32_t **p_indices, size_t *p_count,
                                                     size_t *p_width);
    /// Registers a zero-displacement boundary on arbitrary nodal or reference point components.
    /// @param[in] p_model Target model.
    /// @param[in] p_instance Instance name for nodal boundaries, otherwise NULL.
    /// @param[in] p_node_set Node set for nodal boundaries, otherwise NULL.
    /// @param[in] p_reference Reference point index, or -1 for nodal boundaries.
    /// @param[in] p_axes Component mask, with bit i corresponding to indexDoF i.
    /// @param[in] p_name Boundary name.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_add_boundary_components(torchfea_model *p_model,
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
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_set_continuation(torchfea_model *p_model,
                                                           const torchfea_continuation *p_options);
    /// Reads the load-stepping settings from the model.
    ///
    /// @param[in] p_model Native model handle used for this operation.
    /// @param[out] p_options Receives the load continuation settings.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_get_continuation(const torchfea_model *p_model,
                                                           torchfea_continuation *p_options);
    /// Solves with registered loads and optional initial generalized coordinates. A null tolerance uses
    /// the configured Python convergence rule. A supplied tolerance bounds the converged residual.
    ///
    /// @param[in] p_model Native model handle used for this operation.
    /// @param[in] p_initial Starting coordinates in reduced degree-of-freedom order.
    /// @param[in] p_count Length of the optional initial coordinate vector.
    /// @param[in] p_tolerance Optional strict tolerance. Pass NULL to use the configured legacy convergence test.
    /// @param[out] p_out_result Receives an owned result handle. Release it with torchfea_free_result().
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_solve_equilibrium(const torchfea_model *p_model,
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
    /// @param[out] p_out_result Receives an owned result handle. Release it with torchfea_free_result().
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_solve_from(const torchfea_model *p_model, const double *p_initial,
                                                     size_t p_count, double p_tolerance,
                                                     torchfea_result **p_out_result);
    /// Reads convergence and the achieved load factor of a complete or partial solve.
    ///
    /// @param[in] p_result Saved equilibrium fields and diagnostics.
    /// @param[out] p_converged Receives the convergence flag of the stored equilibrium.
    /// @param[out] p_factor Fraction of the prescribed load reached by the solve.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_result_convergence(const torchfea_result *p_result,
                                                             bool *p_converged, double *p_factor);
    /// Copies last accepted increment timings. Stage 0/1/2/3 denotes assembly/linear/search/step.
    ///
    /// @param[in] p_result Saved equilibrium fields and diagnostics.
    /// @param[in] p_stage Index of the recorded solver stage.
    /// @param[out] p_out Timing samples in seconds. Pass NULL with zero count to query the size.
    /// @param[in] p_count Number of entries in the supplied buffer.
    /// @param[out] p_size Receives the number of entries required.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_result_timings(const torchfea_result *p_result, int32_t p_stage,
                                                         double *p_out, size_t p_count, size_t *p_size);
    /// Loads a native result archive for postprocessing, without a retained factorization.
    /// @param[in] p_path UTF-8 archive path.
    /// @param[out] p_out Receives an owned result for torchfea_free_result.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_load_result(const char *p_path, torchfea_result **p_out);
    /// Reads the native wall-clock solve time in seconds.
    /// @param[in] p_result Converged result handle.
    /// @param[out] p_out Receives elapsed time in seconds.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_result_time(const torchfea_result *p_result, double *p_out);
    /// Borrows the immutable name of the model's C3D4 instance until model destruction.
    /// @param[in] p_model Native model handle.
    /// @param[out] p_out Receives a borrowed UTF-8 name.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_instance_name(const torchfea_model *p_model, const char **p_out);
    /// Expands reduced coordinates to Cartesian positions in mesh node order.
    /// @param[in] p_model Native model handle.
    /// @param[in] p_gc Contiguous reduced equilibrium coordinates.
    /// @param[in] p_count Number of input or output doubles.
    /// @param[out] p_out Writable node_count by 3 buffer in mesh order.
    /// @param[in] p_out_count Number of writable nodal coordinates.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_positions(const torchfea_model *p_model, const double *p_gc,
                                                    size_t p_count, double *p_out, size_t p_out_count);
    /// Applies material assignments and their design tensors from a compatible assembly snapshot.
    ///
    /// @param[in] p_model Native model handle used for this operation.
    /// @param[in] p_id Handle identifying a registered assembly snapshot.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_apply_material_snapshot(torchfea_model *p_model, int64_t p_id);
    /// Shares an immutable assembly with the LibTorch tensor operators.
    /// @param[in] p_model Native model to snapshot.
    /// @param[out] p_id Receives a process-local ID for torchfea_release_tensor_assembly.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_share_tensor_assembly(const torchfea_model *p_model, int64_t *p_id);
    /// Releases a tensor operator snapshot after dispatch.
    /// @param[in] p_id Snapshot ID from torchfea_share_tensor_assembly.
    TORCHFEA_API void torchfea_release_tensor_assembly(int64_t p_id);
    /// Copies the model setup, sharing the immutable mesh.
    /// @param[in] p_model Native model handle.
    /// @param[out] p_out Receives an independent model for torchfea_free_model.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_clone_model(const torchfea_model *p_model, torchfea_model **p_out);
    /// Reads the number of registered objects of a given kind.
    /// @param[in] p_model Native model handle.
    /// @param[in] p_kind Assembly object category.
    /// @param[out] p_out Receives the registered object count.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_item_count(const torchfea_model *p_model, torchfea_item_kind p_kind,
                                                     size_t *p_out);
    /// Reads an object. Strings are valid until the next item_info call on the same thread.
    /// @param[in] p_model Native model handle.
    /// @param[in] p_kind Assembly object category.
    /// @param[in] p_index Zero-based object index within its category.
    /// @param[out] p_out Receives the object description.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_get_item_info(const torchfea_model *p_model,
                                                        torchfea_item_kind p_kind, size_t p_index,
                                                        torchfea_item_info *p_out);
    /// Updates one registered pressure in insertion order.
    /// @param[in,out] p_model Native model handle.
    /// @param[in] p_index Zero-based object index within its category.
    /// @param[in] p_value Finite pressure in model units.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_set_pressure(torchfea_model *p_model, size_t p_index,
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
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_add_vector_load(torchfea_model *p_model, int32_t p_kind,
                                                          const char *p_instance, const char *p_set,
                                                          int32_t p_reference, const double *p_values,
                                                          const char *p_name);
    /// Reads a load's kind in registration order. Pressure is zero.
    ///
    /// @param[in] p_model Native model handle used for this operation.
    /// @param[in] p_index Zero-based entry within the selected collection.
    /// @param[out] p_kind Receives the native load kind at the specified index.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_load_kind(const torchfea_model *p_model, size_t p_index,
                                                    int32_t *p_kind);
    /// Adds or replaces a named set of zero-based node rows, or removes it when p_delete is nonzero.
    ///
    /// @param[in] p_model Native model handle used for this operation.
    /// @param[in] p_name Registered name used for lookup.
    /// @param[in] p_nodes Zero-based node indices to store in the set.
    /// @param[in] p_count Number of entries in the supplied buffer.
    /// @param[in] p_delete Nonzero to remove the named set.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_set_node_set(torchfea_model *p_model, const char *p_name,
                                                       const int32_t *p_nodes, size_t p_count,
                                                       int32_t p_delete);
    /// Sets all components of the selected load.
    ///
    /// @param[in] p_model Native model handle used for this operation.
    /// @param[in] p_index Zero-based entry within the selected collection.
    /// @param[in] p_values Values corresponding to the entries in index order.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_set_load_parameters(torchfea_model *p_model, size_t p_index,
                                                              torchfea_array p_values);
    /// Registers a named fixed boundary.
    /// @param[in,out] p_model Native model handle.
    /// @param[in] p_instance UTF-8 instance name.
    /// @param[in] p_set_name UTF-8 node set name.
    /// @param[in] p_name Optional UTF-8 registration name.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_add_named_boundary(torchfea_model *p_model, const char *p_instance,
                                                             const char *p_set_name, const char *p_name);
    /// Registers a named reference point and returns its native index.
    /// @param[in,out] p_model Native model handle.
    /// @param[in] p_x Reference X coordinate.
    /// @param[in] p_y Reference Y coordinate.
    /// @param[in] p_z Reference Z coordinate.
    /// @param[in] p_name Optional UTF-8 registration name.
    /// @param[out] p_out Receives the new reference index.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_add_named_reference(torchfea_model *p_model, double p_x, double p_y,
                                                              double p_z, const char *p_name, int32_t *p_out);
    /// Registers a named rigid coupling.
    /// @param[in,out] p_model Native model handle.
    /// @param[in] p_instance UTF-8 instance name.
    /// @param[in] p_set_name UTF-8 node set name.
    /// @param[in] p_reference Zero-based reference point index.
    /// @param[in] p_name Optional UTF-8 registration name.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_add_named_couple(torchfea_model *p_model, const char *p_instance,
                                                           const char *p_set_name, int32_t p_reference,
                                                           const char *p_name);
    /// Reads the configured convergence tolerance and iteration limit.
    /// @param[in] p_model Native model handle.
    /// @param[out] p_tolerance Maximum absolute reduced residual.
    /// @param[out] p_iterations Maximum Newton iteration count.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_get_solver_options(const torchfea_model *p_model,
                                                             double *p_tolerance, int32_t *p_iterations);
    /// Sets the convergence tolerance and iteration limit for this model.
    /// @param[in,out] p_model Native model handle.
    /// @param[in] p_tolerance Maximum absolute reduced residual.
    /// @param[in] p_iterations Maximum Newton iteration count.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_set_solver_options(torchfea_model *p_model, double p_tolerance,
                                                             int32_t p_iterations);

    /// Selects the execution device for static equilibrium and adjoint assembly on this model.
    /// @param[in,out] p_model Model whose future solves use this device (default CPU).
    /// @param[in] p_device Device name: cpu, cuda, or cuda:N. Host ABI arrays stay on the CPU.
    /// @return Status indicating success or an unavailable or invalid device.
    TORCHFEA_API torchfea_status torchfea_set_solver_device(torchfea_model *p_model, const char *p_device);
    /// Archives the model with an optional source snapshot.
    /// @param[in] p_model Native model handle.
    /// @param[in] p_path UTF-8 archive path.
    /// @param[in] p_include_source Includes the native source snapshot.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_save_model_options(const torchfea_model *p_model,
                                                             const char *p_path, bool p_include_source);
    /// Copies reduced coordinates. Pass NULL and a zero length to query the count.
    /// @param[in] p_result Converged result handle.
    /// @param[out] p_out Writable reduced coordinates, or NULL for a size query.
    /// @param[in] p_count Number of input or output doubles.
    /// @param[out] p_out_count Number of coordinate values.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_coordinates(const torchfea_result *p_result, double *p_out,
                                                      size_t p_count, size_t *p_out_count);
    /// Returns the ABI revision of the loaded library.
    /// @return ABI revision for comparison with TORCHFEA_ABI_VERSION.
    TORCHFEA_API uint32_t torchfea_abi_version(void);
    /// Returns the last error on the calling thread.
    /// @return Borrowed UTF-8 description valid until the next failure on this thread.
    TORCHFEA_API const char *torchfea_error(void);
    /// Releases an owned model.
    /// @param[in] p_model Owned handle, or NULL.
    TORCHFEA_API void torchfea_free_model(torchfea_model *p_model);
    /// Releases an owned result.
    /// @param[in] p_result Owned handle, or NULL.
    TORCHFEA_API void torchfea_free_result(torchfea_result *p_result);
    /// Builds a common mesh for independent or mechanically coupled instances.
    /// @param[in] p_instances Placed meshes in redundant-coordinate order.
    /// @param[in] p_count Number of placed meshes.
    /// @param[in] p_tables Named local connectivity buffers, copied during this call.
    /// @param[in] p_table_count Number of tables, possibly zero.
    /// @param[out] p_out_model Owned model released by torchfea_free_model.
    /// @return Native status.
    TORCHFEA_API torchfea_status torchfea_create_assembly(const torchfea_instance_mesh *p_instances,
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
    TORCHFEA_API torchfea_status torchfea_set_block_material(torchfea_model *p_model, const char *p_instance,
        const char *p_block, const char *p_region, const char *p_law, const int32_t *p_rows, size_t p_row_count,
        const torchfea_material_parameter *p_parameters, size_t p_count);
    /// Sets the structural participation of a placed instance in the assembly.
    /// @param[in,out] p_model Model owning the instance.
    /// @param[in] p_name Placed instance name.
    /// @param[in] p_enabled Whether to assemble its solid elements.
    /// @return Native status.
    TORCHFEA_API torchfea_status torchfea_set_instance_enabled(torchfea_model *p_model, const char *p_name,
                                                               bool p_enabled);
    /// Borrows the original input deck, valid for the lifetime of the model.
    /// @param[in] p_model Model to inspect.
    /// @param[out] p_text Source bytes, possibly empty for authored meshes.
    /// @param[out] p_size Number of source bytes.
    /// @return Native status.
    TORCHFEA_API torchfea_status torchfea_input_text(const torchfea_model *p_model, const char **p_text, size_t *p_size);
    /// Imports the C3D4 solid part and its named sets.
    /// @param[in] p_path UTF-8 filesystem path.
    /// @param[out] p_out_model Receives an owned handle for torchfea_free_model, or NULL on failure.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_read_inp(const char *p_path, torchfea_model **p_out_model);
    /// Constructs an analysis from a length-delimited INP deck in memory.
    /// @param[in] p_text Input bytes, borrowed for this call.
    /// @param[in] p_length Number of bytes.
    /// @param[out] p_out_model Owned handle released with torchfea_free_model.
    /// @return Native status.
    TORCHFEA_API torchfea_status torchfea_read_inp_text(const char *p_text, size_t p_length,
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
    /// @param[out] p_out_model Receives an owned handle for torchfea_free_model, or NULL on failure.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_load_model(const char *p_path, torchfea_model **p_out_model);
    /// Adds a follower pressure to an oriented surface.
    /// @param[in,out] p_model Live model handle.
    /// @param[in] p_instance UTF-8 instance name.
    /// @param[in] p_surface UTF-8 element surface name.
    /// @param[in] p_pressure Finite pressure in model stress units.
    /// @param[in] p_name Optional UTF-8 load name. NULL assigns a name in insertion order.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_add_pressure(torchfea_model *p_model, const char *p_instance,
                                                       const char *p_surface, double p_pressure,
                                                       const char *p_name);
    /// Fixes all three translations of each node in a set.
    /// @param[in,out] p_model Live model handle.
    /// @param[in] p_instance UTF-8 instance name.
    /// @param[in] p_node_set UTF-8 node set name.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_fix_nodes(torchfea_model *p_model, const char *p_instance,
                                                    const char *p_node_set);
    /// Creates a reference point with three translation and three rotation coordinates.
    /// @param[in,out] p_model Live model handle.
    /// @param[in] p_x Reference X coordinate.
    /// @param[in] p_y Reference Y coordinate.
    /// @param[in] p_z Reference Z coordinate.
    /// @param[out] p_out_index Receives the zero-based reference point index.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_add_reference_point(torchfea_model *p_model, double p_x, double p_y,
                                                              double p_z, int32_t *p_out_index);
    /// Couples a set of nodes to the finite rotation of a reference point.
    /// @param[in,out] p_model Live model handle.
    /// @param[in] p_instance UTF-8 instance name.
    /// @param[in] p_node_set UTF-8 node set name.
    /// @param[in] p_reference Zero-based reference point index.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_couple(torchfea_model *p_model, const char *p_instance,
                                                 const char *p_node_set, int32_t p_reference);
    /// Archives the INP, analysis setup and native source snapshot.
    /// @param[in] p_model Live model handle.
    /// @param[in] p_path UTF-8 filesystem path.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_save_model(const torchfea_model *p_model, const char *p_path);
    /// Borrows immutable reference coordinates, C3D4 connectivity and optional exterior triangles.
    /// @param[in] p_model Live model handle.
    /// @param[in] p_surface Optional UTF-8 surface name. NULL omits faces.
    /// @param[out] p_out_view Borrowed arrays remain valid until model destruction.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_mesh(const torchfea_model *p_model, const char *p_surface,
                                               torchfea_mesh_view *p_out_view);
    /// Solves reduced static equilibrium.
    /// @param[in] p_model Live model handle.
    /// @param[in] p_load_parameters Flattened load parameter overrides in load insertion order. NULL uses
    /// saved values.
    /// @param[in] p_count Length of the override array, zero for NULL.
    /// @param[in] p_tolerance Maximum absolute reduced residual.
    /// @param[in] p_log_path Optional UTF-8 path for the iteration log.
    /// @param[out] p_out_result Receives an owned result for torchfea_free_result, or NULL on failure.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_solve(const torchfea_model *p_model,
                                                const double *p_load_parameters, size_t p_count,
                                                double p_tolerance, const char *p_log_path,
                                                torchfea_result **p_out_result);
    /// Reads convergence statistics and the displacement row count.
    /// @param[in] p_result Owned equilibrium result.
    /// @param[out] p_out_info Receives the scale-independent array length and solver statistics.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_get_result_info(const torchfea_result *p_result,
                                                          torchfea_result_info *p_out_info);
    /// Writes the equilibrium state to a NumPy archive.
    /// @param[in] p_result Owned equilibrium result.
    /// @param[in] p_path UTF-8 filesystem path.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_save_result(const torchfea_result *p_result, const char *p_path);
    /// Copies nodal displacement to the caller.
    /// @param[in] p_result Owned equilibrium result.
    /// @param[out] p_out Writable [node_count,3] row-major buffer.
    /// @param[in] p_count Number of doubles in the output buffer.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_displacement(const torchfea_result *p_result, double *p_out,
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
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_with_nodes(const torchfea_model *p_model, torchfea_array p_nodes,
                                                     torchfea_model **p_out);
    /// Copies the scalar load values stored at equilibrium. NULL output queries the count.
    ///
    /// @param[in] p_result Saved equilibrium fields and diagnostics.
    /// @param[out] p_out Packed load values. Pass NULL with zero count to query the size.
    /// @param[in] p_count Number of entries in the supplied buffer.
    /// @param[out] p_size Receives the number of entries required.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_result_loads(const torchfea_result *p_result, double *p_out,
                                                       size_t p_count, size_t *p_size);
    /// Borrows the saved load name until result destruction; older archives return NULL.
    ///
    /// @param[in] p_result Saved equilibrium fields and diagnostics.
    /// @param[in] p_index Zero-based entry within the selected collection.
    /// @param[out] p_out Receives the borrowed name, valid while the result is alive.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_result_load_name(const torchfea_result *p_result, size_t p_index,
                                                           const char **p_out);
    /// Evaluates the objective partials synchronously at the saved equilibrium.
    ///
    /// @param[in] p_context Caller-owned state passed to torchfea_get_sensitivity().
    /// @param[out] p_gc Receives the objective gradient with respect to independent coordinates.
    /// @param[in] p_gc_count Number of independent coordinates.
    /// @param[out] p_design Receives the direct design gradient at fixed coordinates.
    /// @param[in] p_design_count Number of design variables.
    /// @return True when both output buffers have been filled successfully.
    typedef bool (*torchfea_objective_derivatives)(void *p_context, double *p_gc, size_t p_gc_count,
                                                   double *p_design, size_t p_design_count);
    /// Differentiates the contraction of the adjoint with the residual at fixed coordinates.
    ///
    /// @param[in] p_context Caller-owned state passed to torchfea_get_sensitivity().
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
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_get_sensitivity(const torchfea_model *p_model, torchfea_array p_gc,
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
    /// @param[out] p_graph Optional destination for the retained graph. Release it with torchfea_free_graph().
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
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
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_backward(const torchfea_graph *p_graph, torchfea_array p_seed,
                                                   double *p_gc, double *p_nodes, double *p_loads);
    /// Releases storage owned by a dependency graph.
    ///
    /// @param[in] p_graph Owned graph to release.
    TORCHFEA_API void torchfea_free_graph(torchfea_graph *p_graph);
#ifdef __cplusplus
}
#endif
#endif
