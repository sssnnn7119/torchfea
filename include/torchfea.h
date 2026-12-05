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
#define TORCHFEA_ABI_VERSION 1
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
    /// Solves reduced static equilibrium and optionally retains its pressure adjoint.
    /// @param[in] p_model Live model handle.
    /// @param[in] p_pressures Pressure overrides in load insertion order. NULL uses saved values.
    /// @param[in] p_count Length of the override array, zero for NULL.
    /// @param[in] p_tolerance Maximum absolute reduced residual.
    /// @param[in] p_keep_adjoint Retains the factorization for first-order pressure derivatives.
    /// @param[in] p_log_path Optional UTF-8 path for the iteration log.
    /// @param[out] p_out_result Receives an owned result for torchfea_free_result, or NULL on failure.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_solve(const torchfea_model *p_model,
                                                const double *p_pressures, size_t p_count,
                                                double p_tolerance, bool p_keep_adjoint,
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
    /// Applies the transpose of the equilibrium pressure Jacobian.
    /// @param[in] p_result Owned equilibrium result.
    /// @param[in] p_seed Upstream [node_count,3] row-major displacement derivative.
    /// @param[in] p_seed_count Number of doubles in the seed.
    /// @param[out] p_out Writable pressure gradient in load insertion order, NULL for zero pressures.
    /// @param[in] p_pressure_count Number of pressure loads in the solved state.
    /// @return TORCHFEA_OK on success, otherwise consult torchfea_error().
    TORCHFEA_API torchfea_status torchfea_pressure_vjp(const torchfea_result *p_result,
                                                       const double *p_seed, size_t p_seed_count,
                                                       double *p_out, size_t p_pressure_count);
#ifdef __cplusplus
}
#endif
#endif
