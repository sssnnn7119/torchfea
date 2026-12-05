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
    typedef enum torchfea_status
    {
        TORCHFEA_OK,
        TORCHFEA_INVALID_ARGUMENT,
        TORCHFEA_FAILURE
    } torchfea_status;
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
        TORCHFEA_COUPLE
    } torchfea_item_kind;
    typedef struct torchfea_item_info
    {
        const char *name, *instance, *set_name;
        double value, location[3];
        int32_t reference;
    } torchfea_item_info;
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
    TORCHFEA_API torchfea_status torchfea_clone_model(const torchfea_model *p_model,
                                                      torchfea_model **p_out);
    /// Reads the number of registered objects of a given kind.
    /// @param[in] p_model Native model handle.
    /// @param[in] p_kind Assembly object category.
    /// @param[out] p_out Receives the registered object count.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_item_count(const torchfea_model *p_model,
                                                     torchfea_item_kind p_kind, size_t *p_out);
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
    /// Registers a named fixed boundary.
    /// @param[in,out] p_model Native model handle.
    /// @param[in] p_instance UTF-8 instance name.
    /// @param[in] p_set_name UTF-8 node set name.
    /// @param[in] p_name Optional UTF-8 registration name.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_add_named_boundary(torchfea_model *p_model,
                                                             const char *p_instance, const char *p_set_name,
                                                             const char *p_name);
    /// Registers a named reference point and returns its native index.
    /// @param[in,out] p_model Native model handle.
    /// @param[in] p_x Reference X coordinate.
    /// @param[in] p_y Reference Y coordinate.
    /// @param[in] p_z Reference Z coordinate.
    /// @param[in] p_name Optional UTF-8 registration name.
    /// @param[out] p_out Receives the new reference index.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_add_named_reference(torchfea_model *p_model, double p_x,
                                                              double p_y, double p_z, const char *p_name,
                                                              int32_t *p_out);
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
    /// Imports the C3D4 solid part and its named sets.
    /// @param[in] p_path UTF-8 filesystem path.
    /// @param[out] p_out_model Receives an owned handle for torchfea_free_model, or NULL on failure.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_read_inp(const char *p_path, torchfea_model **p_out_model);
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
    TORCHFEA_API torchfea_status torchfea_add_reference_point(torchfea_model *p_model, double p_x,
                                                              double p_y, double p_z,
                                                              int32_t *p_out_index);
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
    /// @param[in] p_pressures Pressure overrides in load insertion order. NULL uses saved values.
    /// @param[in] p_count Length of the override array, zero for NULL.
    /// @param[in] p_tolerance Maximum absolute reduced residual.
    /// @param[in] p_log_path Optional UTF-8 path for the iteration log.
    /// @param[out] p_out_result Receives an owned result for torchfea_free_result, or NULL on failure.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_solve(const torchfea_model *p_model,
                                                const double *p_pressures, size_t p_count,
                                                double p_tolerance,
                                                const char *p_log_path, torchfea_result **p_out_result);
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
    TORCHFEA_API torchfea_status torchfea_save_result(const torchfea_result *p_result,
                                                      const char *p_path);
    /// Copies nodal displacement to the caller.
    /// @param[in] p_result Owned equilibrium result.
    /// @param[out] p_out Writable [node_count,3] row-major buffer.
    /// @param[in] p_count Number of doubles in the output buffer.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_displacement(const torchfea_result *p_result, double *p_out,
                                                       size_t p_count);
    typedef struct torchfea_graph torchfea_graph;
    typedef struct torchfea_array
    {
        const double *data;
        size_t count;
    } torchfea_array;
    typedef enum torchfea_field { TORCHFEA_DISPLACEMENT, TORCHFEA_FORCE } torchfea_field;

    /// Creates an independent model with new reference nodes [N,3] and the same configuration.
    TORCHFEA_API torchfea_status torchfea_with_nodes(const torchfea_model *p_model, torchfea_array p_nodes,
                                                      torchfea_model **p_out);
    /// Copies the scalar load values stored at equilibrium. NULL output queries the count.
    TORCHFEA_API torchfea_status torchfea_result_loads(const torchfea_result *p_result, double *p_out,
                                                        size_t p_count, size_t *p_size);
    /// Borrows the saved load name until result destruction; older archives return NULL.
    TORCHFEA_API torchfea_status torchfea_result_load_name(const torchfea_result *p_result, size_t p_index,
                                                           const char **p_out);
    /// Callbacks run synchronously on the calling thread. Return false on failure.
    /// Write partial J/GC and direct J/design at fixed GC to the two output arrays.
    typedef bool (*torchfea_objective_derivatives)(void *p_context, double *p_gc, size_t p_gc_count,
                                                   double *p_design, size_t p_design_count);
    /// Write d(W.T R)/d(design) at fixed GC and supplied W.
    typedef bool (*torchfea_work_derivative)(void *p_context, const double *p_w, size_t p_gc_count,
                                             double *p_design, size_t p_design_count);
    /// Factorizes the tangent, solves K W = -J/GC, and returns the sum of the direct and work derivatives.
    TORCHFEA_API torchfea_status torchfea_get_sensitivity(const torchfea_model *p_model, torchfea_array p_gc,
                                torchfea_objective_derivatives p_objective, torchfea_work_derivative p_work,
                                void *p_context, double *p_out, size_t p_design_count);
    /// Evaluates a field at independent (GC, reference nodes, load values). Output is GC-sized for force,
    /// or [N,3] for displacement. A non-NULL graph output retains operations for subsequent backward calls.
    TORCHFEA_API torchfea_status torchfea_assembly_field(const torchfea_model *p_model, torchfea_field p_field,
                                    torchfea_array p_gc, torchfea_array p_nodes, torchfea_array p_loads,
                                    double *p_out, size_t p_count, torchfea_graph **p_graph);
    /// Differentiates an assembly field with the upstream gradient. Optional output buffers match the
    /// lengths of GC, nodes and loads passed to assembly_field, respectively.
    TORCHFEA_API torchfea_status torchfea_backward(const torchfea_graph *p_graph, torchfea_array p_seed,
                                    double *p_gc, double *p_nodes, double *p_loads);
    TORCHFEA_API void torchfea_free_graph(torchfea_graph *p_graph);
#ifdef __cplusplus
}
#endif
#endif
