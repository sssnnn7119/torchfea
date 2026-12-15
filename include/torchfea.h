#ifndef TORCHFEA_H
#define TORCHFEA_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(TORCHFEA_BUILDING_CAPI)
#define TORCHFEA_API __declspec(dllexport)
#else
#define TORCHFEA_API __declspec(dllimport)
#endif
#elif defined(__GNUC__)
#define TORCHFEA_API __attribute__((visibility("default")))
#else
#define TORCHFEA_API
#endif

#ifdef __cplusplus
extern "C"
{
#endif

/// C99 ABI. Strings are NUL-terminated UTF-8. Inputs are borrowed for the call.
/// Owned handles must be destroyed once. Destroy accepts NULL. Borrowed views
/// must never be destroyed. Serialize operations on the same controller.
typedef enum torchfea_status
{
    TORCHFEA_OK = 0,
    TORCHFEA_INVALID_ARGUMENT = 1,
    TORCHFEA_OUT_OF_RANGE = 2,
    TORCHFEA_IO_ERROR = 3,
    TORCHFEA_OUT_OF_MEMORY = 4,
    TORCHFEA_CALLBACK_ERROR = 5,
    TORCHFEA_RUNTIME_ERROR = 6
} torchfea_status;

typedef struct torchfea_handle_tensor torchfea_handle_tensor;
typedef struct torchfea_handle_fea_inp torchfea_handle_fea_inp;
typedef struct torchfea_handle_fea_controller torchfea_handle_fea_controller;
typedef struct torchfea_handle_assembly_definition torchfea_handle_assembly_definition;
typedef struct torchfea_handle_static_implicit_solver torchfea_handle_static_implicit_solver;
typedef struct torchfea_handle_work_condition torchfea_handle_work_condition;
typedef struct torchfea_handle_load_parameters torchfea_handle_load_parameters;
typedef struct torchfea_handle_static_result torchfea_handle_static_result;
typedef struct torchfea_handle_assembly torchfea_handle_assembly;
typedef struct torchfea_handle_surface_definition torchfea_handle_surface_definition;
typedef struct torchfea_handle_surface torchfea_handle_surface;
typedef struct torchfea_handle_part torchfea_handle_part;
typedef struct torchfea_handle_static_sensitivity_analyzer torchfea_handle_static_sensitivity_analyzer;
typedef struct torchfea_handle_jacobian torchfea_handle_jacobian;
typedef struct torchfea_handle_static_sensitivity_state torchfea_handle_static_sensitivity_state;

typedef struct torchfea_handle_material_definition torchfea_handle_material_definition;
typedef struct torchfea_handle_element_energy_definition torchfea_handle_element_energy_definition;
typedef struct torchfea_handle_element_energy torchfea_handle_element_energy;
typedef struct torchfea_handle_element_definition torchfea_handle_element_definition;
typedef struct torchfea_handle_part_definition torchfea_handle_part_definition;
typedef struct torchfea_handle_instance_definition torchfea_handle_instance_definition;
typedef struct torchfea_handle_reference_point_definition torchfea_handle_reference_point_definition;
typedef struct torchfea_handle_load_definition torchfea_handle_load_definition;
typedef struct torchfea_handle_constraint_definition torchfea_handle_constraint_definition;
typedef struct torchfea_handle_boundary_definition torchfea_handle_boundary_definition;
typedef struct torchfea_handle_instance torchfea_handle_instance;
typedef struct torchfea_handle_reference_point torchfea_handle_reference_point;
typedef struct torchfea_handle_element_3d torchfea_handle_element_3d;
typedef struct torchfea_handle_materials_base torchfea_handle_materials_base;
typedef struct torchfea_handle_system torchfea_handle_system;
typedef struct torchfea_handle_sparse_solver torchfea_handle_sparse_solver;

typedef struct torchfea_handle_load torchfea_handle_load;

/// Severity threshold for console and file logging.
typedef enum torchfea_log_level
{
    TORCHFEA_LOG_DEBUG = 0,
    TORCHFEA_LOG_INFO = 1,
    TORCHFEA_LOG_WARNING = 2,
    TORCHFEA_LOG_ERROR = 3
} torchfea_log_level;

/// Initialize with torchfea_function_StaticOptions_get_defaults before editing.
typedef struct torchfea_static_options
{
    int32_t m_maximum_iteration;         ///< Newton iteration limit.
    double m_tolerance;                  ///< Convergence tolerance.
    double m_initial_increment;          ///< First load fraction.
    double m_minimum_increment;          ///< Smallest trial increment.
    double m_maximum_increment;          ///< Largest trial increment.
    double m_cutback_factor;             ///< Failed trial multiplier.
    double m_growth_factor;              ///< Successful trial multiplier.
    int32_t m_maximum_cutbacks;          ///< Retry limit.
    double m_maximum_step_length;        ///< Line search step length bound.
    const char *const *m_worker_devices; ///< Borrowed device names, e.g. "cpu", "cuda:0". NULL for zero entries.
    size_t m_worker_count;               ///< Number of entries. Zero selects a single CPU worker.
} torchfea_static_options;

/// Accepted state metadata. Strings remain valid until the result is destroyed.
typedef struct torchfea_result_info
{
    const char *m_name;             ///< Work condition name.
    const char *m_backend;          ///< Last linear backend, or "not_run".
    const char *m_execution_device; ///< Device name for an executed step.
    double m_factor;                ///< Accepted fraction of the step.
    int32_t m_converged;            ///< One for convergence, zero for a partial or skipped step.
    int32_t m_has_gc;               ///< Zero for a skipped step with no accepted coordinates.
} torchfea_result_info;

/// Connects the solved parameters to the design graph before model construction.
/// @param[in,out] p_definition Temporary model definition borrowed for this callback.
/// @param[in] p_design Differentiable CPU design leaf borrowed for this callback.
/// @param[in] p_context Caller data, possibly NULL.
/// @return TORCHFEA_OK to continue, otherwise a failure status.
typedef torchfea_status (*torchfea_apply_design)(torchfea_handle_assembly_definition *p_definition,
                                                 const torchfea_handle_tensor *p_design, void *p_context);

/// Computes a scalar objective synchronously. State views are borrowed only during the callback.
/// @param[in] p_states States in requested step order.
/// @param[in] p_count Number of selected steps.
/// @param[in] p_context Caller data, possibly NULL.
/// @param[out] p_out_objective Transfer a newly owned scalar tensor to the kernel.
///     Any handle written here is consumed even if the callback reports failure.
/// @return TORCHFEA_OK on success, otherwise a failure status.
typedef torchfea_status (*torchfea_objective)(const torchfea_handle_static_sensitivity_state *const *p_states,
                                              size_t p_count, void *p_context,
                                              torchfea_handle_tensor **p_out_objective);

/* Errors and logging */

/// Reads the most recent failure on this thread. Never returns NULL.
/// @return Borrowed text valid until the next status-returning call on this thread.
TORCHFEA_API const char *torchfea_function_Error_get_last_error(void);

/// Configures native console and append-only file logging.
///
/// @param[in] p_level Console threshold.
/// @param[in] p_path UTF-8 log file path or NULL for console only. Missing parent directories are created.
/// @param[in] p_file_level File threshold.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Logging_enable_logging(torchfea_log_level p_level, const char *p_path,
                                                                      torchfea_log_level p_file_level);

/* Tensor ownership, exchange and operations */

/// Copies contiguous row-major doubles into an owned CPU tensor.
///
/// @param[in] p_data Required input with exactly p_count values, NULL only for an empty tensor.
/// @param[in] p_count Number of doubles, one for a scalar.
/// @param[in] p_shape Nonnegative dimensions. NULL for a scalar.
/// @param[in] p_rank Dimension count, zero for a scalar.
/// @param[out] p_out_tensor Required slot. Owned Tensor on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_Tensor(const double *p_data, size_t p_count, const int64_t *p_shape,
                                                    size_t p_rank, torchfea_handle_tensor **p_out_tensor);

/// Reads dimensions without copying the data.
///
/// @param[in] p_tensor Required Tensor handle.
/// @param[out] p_out_shape Required slot. Dimensions borrowed until destruction, NULL on failure or for scalars.
/// @param[out] p_out_rank Required slot. Rank, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Tensor_get_shape(const torchfea_handle_tensor *p_tensor,
                                                                const int64_t **p_out_shape, size_t *p_out_rank);

/// Copies the tensor to contiguous row-major doubles, ending the graph at this boundary.
///
/// @param[in] p_tensor Required Tensor handle.
/// @param[out] p_out_data Caller buffer, NULL only for zero elements. Unchanged on failure.
/// @param[in] p_capacity Buffer capacity in doubles.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Tensor_copy_to_cpu(const torchfea_handle_tensor *p_tensor,
                                                                  double *p_out_data, size_t p_capacity);

/// Selects one index along a dimension, retaining the autograd graph.
///
/// @param[in] p_tensor Required Tensor handle.
/// @param[in] p_dim Tensor dimension.
/// @param[in] p_index Index in the dimension.
/// @param[out] p_out_tensor Required slot. Owned Tensor on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Tensor_select(const torchfea_handle_tensor *p_tensor, int64_t p_dim,
                                                             int64_t p_index, torchfea_handle_tensor **p_out_tensor);

/// Sums all entries, retaining the autograd graph.
///
/// @param[in] p_tensor Required Tensor handle.
/// @param[out] p_out_tensor Required slot. Owned Tensor on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Tensor_sum(const torchfea_handle_tensor *p_tensor,
                                                          torchfea_handle_tensor **p_out_tensor);

/// Squares each entry, retaining the autograd graph.
///
/// @param[in] p_tensor Required Tensor handle.
/// @param[out] p_out_tensor Required slot. Owned Tensor on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Tensor_square(const torchfea_handle_tensor *p_tensor,
                                                             torchfea_handle_tensor **p_out_tensor);

/// Adds two tensors with broadcasting, retaining the autograd graph.
///
/// @param[in] p_tensor Required Tensor handle.
/// @param[in] p_other Required Tensor handle.
/// @param[out] p_out_tensor Required slot. Owned Tensor on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Tensor_add(const torchfea_handle_tensor *p_tensor,
                                                          const torchfea_handle_tensor *p_other,
                                                          torchfea_handle_tensor **p_out_tensor);

/// Multiplies two tensors with broadcasting, retaining the autograd graph.
///
/// @param[in] p_tensor Required Tensor handle.
/// @param[in] p_other Required Tensor handle.
/// @param[out] p_out_tensor Required slot. Owned Tensor on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Tensor_mul(const torchfea_handle_tensor *p_tensor,
                                                          const torchfea_handle_tensor *p_other,
                                                          torchfea_handle_tensor **p_out_tensor);

/// Imports an owning LibTorch at::Tensor pointer without detaching its graph.
///
/// @param[in] p_aten Owned at::Tensor from the same LibTorch ABI. Consumed on success only. Never pass a data pointer.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Tensor_from_aten(void *p_aten, torchfea_handle_tensor **p_out_tensor);

/// Exports a new LibTorch handle sharing the tensor storage and graph.
///
/// @param[in] p_tensor Required live tensor handle.
/// @param[out] p_out_aten Required slot. Owned at::Tensor pointer or NULL on failure. Transfer to LibTorch or destroy with torchfea_destroy_AtenTensor.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Tensor_to_aten(const torchfea_handle_tensor *p_tensor,
                                                              void **p_out_aten);

/// Moves a tensor to the requested device, preserving autograd.
///
/// @param[in] p_tensor Required live tensor handle.
/// @param[in] p_device Device name such as cpu or cuda:0. NULL selects CPU.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Tensor_to(const torchfea_handle_tensor *p_tensor, const char *p_device,
                                                         torchfea_handle_tensor **p_out_tensor);

/// Slices a dimension with unit stride, preserving autograd.
///
/// @param[in] p_tensor Required live tensor handle.
/// @param[in] p_dim Dimension to slice.
/// @param[in] p_start Inclusive start.
/// @param[in] p_end Exclusive end.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Tensor_slice(const torchfea_handle_tensor *p_tensor, int64_t p_dim,
                                                            int64_t p_start, int64_t p_end,
                                                            torchfea_handle_tensor **p_out_tensor);

/// Changes the shape without breaking the graph.
///
/// @param[in] p_tensor Required live tensor handle.
/// @param[in] p_shape Dimensions, one optional -1. NULL only for rank zero.
/// @param[in] p_rank Number of dimensions.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Tensor_reshape(const torchfea_handle_tensor *p_tensor,
                                                              const int64_t *p_shape, size_t p_rank,
                                                              torchfea_handle_tensor **p_out_tensor);

/// Copies a contiguous row-major int64 representation of an index tensor.
///
/// @param[in] p_tensor Required live tensor handle.
/// @param[out] p_destination Output buffer, NULL only for an empty tensor. Unchanged on failure.
/// @param[in] p_capacity Capacity in int64 entries.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Tensor_copy_indices_to_cpu(const torchfea_handle_tensor *p_tensor,
                                                                          int64_t *p_destination, size_t p_capacity);

/// Copies contiguous row-major int64 indices into an owned CPU tensor.
///
/// @param[in] p_data Source entries. NULL only for zero entries.
/// @param[in] p_count Number of indices.
/// @param[in] p_shape Dimensions. NULL for a scalar.
/// @param[in] p_rank Dimension count.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Tensor_from_indices(const int64_t *p_data, size_t p_count,
                                                                   const int64_t *p_shape, size_t p_rank,
                                                                   torchfea_handle_tensor **p_out_tensor);

/// Counts scalar entries across all dimensions.
///
/// @param[in] p_tensor Required live tensor handle.
/// @param[out] p_out_count Required slot. Entry count, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Tensor_get_numel(const torchfea_handle_tensor *p_tensor,
                                                                size_t *p_out_count);

/// Reports whether the tensor participates in gradient recording.
///
/// @param[in] p_tensor Required live tensor handle.
/// @param[out] p_out_enabled Required slot. One for gradient tracking, zero otherwise or on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Tensor_get_requires_grad(const torchfea_handle_tensor *p_tensor,
                                                                        int32_t *p_out_enabled);

/// Releases an owned Tensor handle.
/// @param[in] p_handle Owned handle or NULL. Invalid after return.
TORCHFEA_API void torchfea_destroy_Tensor(torchfea_handle_tensor *p_handle);

/// Releases an exported tensor that was not transferred to another library.
///
/// @param[in] p_handle Unconsumed owning at::Tensor pointer or NULL.
TORCHFEA_API void torchfea_destroy_AtenTensor(void *p_handle);

/* Input decks */

/// Parses an Abaqus input deck.
///
/// @param[in] p_path Required UTF-8 file path.
/// @param[out] p_out_inp Required slot. Owned FeaInp on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_FeaInp_from_inp(const char *p_path, torchfea_handle_fea_inp **p_out_inp);

/// Imports one named part with its materials, sets and part-local surfaces.
///
/// @param[in] p_inp Required FeaInp handle.
/// @param[in] p_name Exact UTF-8 part name.
/// @param[out] p_out_part Owned definition independent of p_inp. Release with torchfea_destroy_PartDefinition.
/// @return TORCHFEA_OK on success, TORCHFEA_OUT_OF_RANGE for an unknown name, or another error status.
TORCHFEA_API torchfea_status torchfea_function_FeaInp_to_part(const torchfea_handle_fea_inp *p_inp, const char *p_name,
                                                              torchfea_handle_part_definition **p_out_part);

/// Imports model definitions with a default solver and no steps.
///
/// @param[in] p_inp Required FeaInp handle.
/// @param[in] p_create_instance One to include assembly definitions, zero for parts only.
/// @param[out] p_out_controller Required slot. Owned FEAController on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_FeaInp_to_controller(const torchfea_handle_fea_inp *p_inp,
                                                                    int32_t p_create_instance,
                                                                    torchfea_handle_fea_controller **p_out_controller);

/// Exports a model and its steps using the native default export settings.
///
/// @param[in] p_controller Required FEAController handle.
/// @param[out] p_out_inp Required slot. Owned FeaInp on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_FeaInp_from_controller(
    const torchfea_handle_fea_controller *p_controller, torchfea_handle_fea_inp **p_out_inp);

/// Writes the source-preserving input deck.
///
/// @param[in] p_inp Required FeaInp handle.
/// @param[in] p_path Required UTF-8 file path.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_FeaInp_to_inp(const torchfea_handle_fea_inp *p_inp, const char *p_path);

/// Exports a model with explicit native INP step and interaction settings.
///
/// @param[in] p_controller Required live fea controller handle.
/// @param[in] p_nlgeom One for geometric nonlinearity or zero to disable.
/// @param[in] p_initial_increment First load increment.
/// @param[in] p_minimum_increment Minimum accepted increment.
/// @param[in] p_maximum_increment Maximum accepted increment.
/// @param[in] p_maximum_increments Maximum number of increments per step.
/// @param[in] p_native_interactions One for native Abaqus interaction mappings, zero for TorchFEA records.
/// @param[out] p_out_inp Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_FeaInp_from_controller_with_options(
    const torchfea_handle_fea_controller *p_controller, int32_t p_nlgeom, double p_initial_increment,
    double p_minimum_increment, double p_maximum_increment, int64_t p_maximum_increments, int32_t p_native_interactions,
    torchfea_handle_fea_inp **p_out_inp);

/// Releases an owned FeaInp handle.
/// @param[in] p_handle Owned handle or NULL. Invalid after return.
TORCHFEA_API void torchfea_destroy_FeaInp(torchfea_handle_fea_inp *p_handle);

/* Independent solid energies and pointwise topology inputs.
 * Topology-specific functions report TORCHFEA_RUNTIME_ERROR when the module is disabled.
 * Model and components are borrowed from their direct parent. */

/// Attach a named material-independent energy.
/// @param[in] p_element Unique editable solid block.
/// @param[in] p_energy Energy retained by the block.
/// @param[in] p_name Nonempty energy name within the block.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3DDefinition_add_energy(
    torchfea_handle_element_definition *p_element, const torchfea_handle_element_energy_definition *p_energy,
    const char *p_name);

/// Remove a named energy from an editable block.
/// @param[in] p_element Unique editable solid block.
/// @param[in] p_name Nonempty energy name within the block.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_Element3DDefinition_delete_energy(torchfea_handle_element_definition *p_element, const char *p_name);

/// Read the energy count of a solid block.
/// @param[in] p_element Solid block definition.
/// @param[out] p_out_count Number of energy terms.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3DDefinition_get_energy_count(
    const torchfea_handle_element_definition *p_element, size_t *p_out_count);

/// Read the energy name of a solid block.
/// @param[in] p_element Solid block definition.
/// @param[in] p_index Zero-based index in name order.
/// @param[out] p_out_name Borrowed name, valid until mutation or destruction.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3DDefinition_get_energy_name(
    const torchfea_handle_element_definition *p_element, size_t p_index, const char **p_out_name);

/// Read the energy definition of a solid block.
/// @param[in] p_element Solid block definition.
/// @param[in] p_name Nonempty energy name within the block.
/// @param[out] p_out_energy Owned energy definition.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3DDefinition_get_energy(
    const torchfea_handle_element_definition *p_element, const char *p_name,
    torchfea_handle_element_energy_definition **p_out_energy);

/// Identify the concrete energy law.
/// @param[in] p_definition Immutable energy definition.
/// @param[out] p_out_type Borrowed class name.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ElementEnergyDefinition_get_type(
    const torchfea_handle_element_energy_definition *p_definition, const char **p_out_type);

/// Release one owned energy definition.
/// @param[in] p_handle Owned definition or NULL.
TORCHFEA_API void torchfea_destroy_ElementEnergyDefinition(torchfea_handle_element_energy_definition *p_handle);

/// Borrow a working energy from a solid.
/// @param[in] p_element Working solid.
/// @param[in] p_name Nonempty energy name within the block.
/// @param[out] p_out_view Borrowed energy model.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_energy(torchfea_handle_element_3d *p_element,
                                                                    const char *p_name,
                                                                    torchfea_handle_element_energy **p_out_view);

/// Borrows a read-only energy from a Element3D view.
/// @param[in] p_element Live parent, including a read-only objective view.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_view Borrowed until the parent view expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_const_energy(
    const torchfea_handle_element_3d *p_element, const char *p_name, const torchfea_handle_element_energy **p_out_view);

/// Evaluate a single integrated energy contribution.
/// @param[in] p_component Prepared penalty term.
/// @param[in] p_u Block-local displacements [element,node,3].
/// @param[out] p_out_value Owned tensor on success.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ElementEnergy_get_potential_energy(
    const torchfea_handle_element_energy *p_component, const torchfea_handle_tensor *p_u,
    torchfea_handle_tensor **p_out_value);

/// Evaluate local force and optional stiffness before assembly.
/// @param[in] p_component Prepared penalty term.
/// @param[in] p_u Block-local displacements [element,node,3].
/// @param[in] p_tangent Nonzero to compute the tangent.
/// @param[out] p_out_force Owned [E,A,3] force.
/// @param[out] p_out_tangent Owned [E,A,A,3,3] tangent or NULL if disabled.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ElementEnergy_get_force_and_tangent(
    const torchfea_handle_element_energy *p_component, const torchfea_handle_tensor *p_u, int32_t p_tangent,
    torchfea_handle_tensor **p_out_force, torchfea_handle_tensor **p_out_tangent);

/// Wrap a material with a final integration point multiplier.
/// @param[in] p_material Constitutive law retained by the wrapper.
/// @param[in] p_material_ratio Final multipliers in [0,1], scalar, [E,1] or [E,Q].
/// @param[out] p_out_material Owned material definition.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_WeightedMaterialDefinition(
    const torchfea_handle_material_definition *p_material, const torchfea_handle_tensor *p_material_ratio,
    torchfea_handle_material_definition **p_out_material);

/// Read the wrapped material definition.
/// @param[in] p_definition Weighted material definition.
/// @param[out] p_out_material Owned material definition.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_WeightedMaterialDefinition_get_material(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_material_definition **p_out_material);

/// Borrow the wrapped working material.
/// @param[in] p_material Working weighted material.
/// @param[out] p_out_view Borrowed wrapped material.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_WeightedMaterial_get_material(
    torchfea_handle_materials_base *p_material, torchfea_handle_materials_base **p_out_view);

/// Borrows a read-only material from a WeightedMaterial view.
/// @param[in] p_material Live parent, including a read-only objective view.
/// @param[out] p_out_view Borrowed until the parent view expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_WeightedMaterial_get_const_material(
    const torchfea_handle_materials_base *p_material, const torchfea_handle_materials_base **p_out_view);

/// Integrate physical density over the selected material region.
/// @param[in] p_material Weighted material model.
/// @param[in] p_density Physical density in full block order.
/// @param[out] p_out_value Owned tensor on success.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_WeightedMaterial_get_volume_fraction(
    const torchfea_handle_materials_base *p_material, const torchfea_handle_tensor *p_density,
    torchfea_handle_tensor **p_out_value);

/// Define skew-gradient stabilization.
/// @param[in] p_penalty_factor Nonnegative coefficients, scalar, [E,1] or [E,Q].
/// @param[out] p_out_energy Owned energy definition.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_FSkewPenaltyDefinition(
    const torchfea_handle_tensor *p_penalty_factor, torchfea_handle_element_energy_definition **p_out_energy);

/// Read material ratio from WeightedMaterialDefinition.
/// @param[in] p_definition Weighted material definition.
/// @param[out] p_out_value Owned tensor on success.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_WeightedMaterialDefinition_get_material_ratio(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Read material ratio from WeightedMaterial.
/// @param[in] p_material Weighted material model.
/// @param[out] p_out_value Owned tensor on success.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_WeightedMaterial_get_parameters(
    const torchfea_handle_materials_base *p_material, torchfea_handle_tensor **p_out_value);

/// Read the prepared material ratio from WeightedMaterial.
/// @param[in] p_material Weighted material model.
/// @param[out] p_out_value Owned tensor on success.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_WeightedMaterial_get_material_ratio(
    const torchfea_handle_materials_base *p_material, torchfea_handle_tensor **p_out_value);

/// Replace working inputs before preparing the assembly.
/// @param[in] p_material Weighted material model.
/// @param[in] p_material_ratio Final multipliers in [0,1], scalar, [E,1] or [E,Q].
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_WeightedMaterial_set_parameters(
    torchfea_handle_materials_base *p_material, const torchfea_handle_tensor *p_material_ratio);

/// Read penalty factor from FSkewPenaltyDefinition.
/// @param[in] p_definition Immutable energy definition.
/// @param[out] p_out_value Owned tensor on success.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_FSkewPenaltyDefinition_get_penalty_factor(
    const torchfea_handle_element_energy_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Read penalty factor from FSkewPenalty.
/// @param[in] p_energy Working penalty model.
/// @param[out] p_out_value Owned tensor on success.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_FSkewPenalty_get_parameters(
    const torchfea_handle_element_energy *p_energy, torchfea_handle_tensor **p_out_value);

/// Read the prepared penalty factor from FSkewPenalty.
/// @param[in] p_energy Working penalty model.
/// @param[out] p_out_value Owned tensor on success.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_FSkewPenalty_get_penalty_factor(
    const torchfea_handle_element_energy *p_energy, torchfea_handle_tensor **p_out_value);

/// Replace working inputs before preparing the assembly.
/// @param[in] p_energy Working penalty model.
/// @param[in] p_penalty_factor Nonnegative coefficients, scalar, [E,1] or [E,Q].
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_FSkewPenalty_set_parameters(
    torchfea_handle_element_energy *p_energy, const torchfea_handle_tensor *p_penalty_factor);

/* Materials and solid elements */

/// Defines a LinearElastic material.
///
/// @param[in] p_young Young modulus, scalar or per integration point.
/// @param[in] p_poisson Poisson ratio, scalar or per integration point.
/// @param[out] p_out_material Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_create_LinearElasticDefinition(const torchfea_handle_tensor *p_young, const torchfea_handle_tensor *p_poisson,
                                        torchfea_handle_material_definition **p_out_material);

/// Defines a NeoHookean material.
///
/// @param[in] p_mu Shear modulus, scalar or per integration point.
/// @param[in] p_kappa Bulk modulus, scalar or per integration point.
/// @param[out] p_out_material Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_NeoHookeanDefinition(const torchfea_handle_tensor *p_mu,
                                                                  const torchfea_handle_tensor *p_kappa,
                                                                  torchfea_handle_material_definition **p_out_material);

/// Defines a NeoHookeanLnJ material.
///
/// @param[in] p_mu Shear modulus.
/// @param[in] p_kappa Bulk modulus, scalar or per integration point.
/// @param[out] p_out_material Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_create_NeoHookeanLnJDefinition(const torchfea_handle_tensor *p_mu, const torchfea_handle_tensor *p_kappa,
                                        torchfea_handle_material_definition **p_out_material);

/// Defines a MooneyRivlin material.
///
/// @param[in] p_c10 First invariant coefficient.
/// @param[in] p_c01 Second invariant coefficient.
/// @param[in] p_kappa Bulk modulus, scalar or per integration point.
/// @param[out] p_out_material Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_MooneyRivlinDefinition(
    const torchfea_handle_tensor *p_c10, const torchfea_handle_tensor *p_c01, const torchfea_handle_tensor *p_kappa,
    torchfea_handle_material_definition **p_out_material);

/// Defines a Yeoh material.
///
/// @param[in] p_c1 Linear coefficient.
/// @param[in] p_c2 Quadratic coefficient.
/// @param[in] p_c3 Cubic coefficient.
/// @param[in] p_kappa Bulk modulus, scalar or per integration point.
/// @param[out] p_out_material Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_YeohDefinition(const torchfea_handle_tensor *p_c1,
                                                            const torchfea_handle_tensor *p_c2,
                                                            const torchfea_handle_tensor *p_c3,
                                                            const torchfea_handle_tensor *p_kappa,
                                                            torchfea_handle_material_definition **p_out_material);

/// Defines a Gent material.
///
/// @param[in] p_mu Shear modulus.
/// @param[in] p_Jm Limiting first invariant increment.
/// @param[in] p_kappa Bulk modulus, scalar or per integration point.
/// @param[out] p_out_material Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_GentDefinition(const torchfea_handle_tensor *p_mu,
                                                            const torchfea_handle_tensor *p_Jm,
                                                            const torchfea_handle_tensor *p_kappa,
                                                            torchfea_handle_material_definition **p_out_material);

/// Defines an ArrudaBoyce material.
///
/// @param[in] p_mu Shear modulus.
/// @param[in] p_N Number of chain segments.
/// @param[in] p_kappa Bulk modulus, scalar or per integration point.
/// @param[in] p_abaqus_volume Use Abaqus volume energy when nonzero, quadratic otherwise.
/// @param[out] p_out_material Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_ArrudaBoyceDefinition(
    const torchfea_handle_tensor *p_mu, const torchfea_handle_tensor *p_N, const torchfea_handle_tensor *p_kappa,
    int32_t p_abaqus_volume, torchfea_handle_material_definition **p_out_material);

/// Queries the Arruda-Boyce volume law.
/// @param[in] p_definition Material definition handle.
/// @param[out] p_out_enabled Nonzero for the native Abaqus volume energy.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ArrudaBoyceDefinition_get_abaqus_volume(
    const torchfea_handle_material_definition *p_definition, int32_t *p_out_enabled);

/// Defines an Ogden material.
///
/// @param[in] p_mu Shear modulus.
/// @param[in] p_alpha Ogden exponents.
/// @param[in] p_kappa Bulk modulus, scalar or per integration point.
/// @param[out] p_out_material Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_OgdenDefinition(const torchfea_handle_tensor *p_mu,
                                                             const torchfea_handle_tensor *p_alpha,
                                                             const torchfea_handle_tensor *p_kappa,
                                                             torchfea_handle_material_definition **p_out_material);

/// Reports the concrete built-in material class for an imported or constructed definition.
///
/// @param[in] p_definition Required live material definition handle.
/// @param[out] p_out_type Required slot. Class name borrowed for the library lifetime, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_MaterialDefinition_get_type(
    const torchfea_handle_material_definition *p_definition, const char **p_out_type);

/// Reads young from LinearElasticDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_LinearElasticDefinition_get_young(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads poisson from LinearElasticDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_LinearElasticDefinition_get_poisson(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads mu from NeoHookeanDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_NeoHookeanDefinition_get_mu(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads kappa from NeoHookeanDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_NeoHookeanDefinition_get_kappa(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads mu from NeoHookeanLnJDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_NeoHookeanLnJDefinition_get_mu(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads kappa from NeoHookeanLnJDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_NeoHookeanLnJDefinition_get_kappa(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads c10 from MooneyRivlinDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_MooneyRivlinDefinition_get_c10(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads c01 from MooneyRivlinDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_MooneyRivlinDefinition_get_c01(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads kappa from MooneyRivlinDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_MooneyRivlinDefinition_get_kappa(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads c1 from YeohDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_YeohDefinition_get_c1(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads c2 from YeohDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_YeohDefinition_get_c2(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads c3 from YeohDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_YeohDefinition_get_c3(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads kappa from YeohDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_YeohDefinition_get_kappa(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads mu from GentDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_GentDefinition_get_mu(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads Jm from GentDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_GentDefinition_get_jm(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads kappa from GentDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_GentDefinition_get_kappa(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads mu from ArrudaBoyceDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ArrudaBoyceDefinition_get_mu(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads N from ArrudaBoyceDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ArrudaBoyceDefinition_get_n(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads kappa from ArrudaBoyceDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ArrudaBoyceDefinition_get_kappa(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads mu from OgdenDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_OgdenDefinition_get_mu(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads alpha from OgdenDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_OgdenDefinition_get_alpha(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads kappa from OgdenDefinition.
///
/// @param[in] p_definition Live material definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_OgdenDefinition_get_kappa(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Releases an owned MaterialDefinition handle.
///
/// @param[in] p_handle Owned handle or NULL. Invalid after return.
TORCHFEA_API void torchfea_destroy_MaterialDefinition(torchfea_handle_material_definition *p_handle);

/// Defines a C3D4 block with copied connectivity and a shared material.
///
/// @param[in] p_connectivity Required row-major zero-based node indices [count,4].
/// @param[in] p_size Number of indices, count times 4.
/// @param[in] p_material Initial material or NULL to assign materials later.
/// @param[out] p_out_element Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_C3D4Definition(const int64_t *p_connectivity, size_t p_size,
                                                            const torchfea_handle_material_definition *p_material,
                                                            torchfea_handle_element_definition **p_out_element);

/// Defines a C3D6 block with copied connectivity and a shared material.
///
/// @param[in] p_connectivity Required row-major zero-based node indices [count,6].
/// @param[in] p_size Number of indices, count times 6.
/// @param[in] p_material Initial material or NULL to assign materials later.
/// @param[out] p_out_element Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_C3D6Definition(const int64_t *p_connectivity, size_t p_size,
                                                            const torchfea_handle_material_definition *p_material,
                                                            torchfea_handle_element_definition **p_out_element);

/// Defines a C3D8 block with copied connectivity and a shared material.
///
/// @param[in] p_connectivity Required row-major zero-based node indices [count,8].
/// @param[in] p_size Number of indices, count times 8.
/// @param[in] p_material Initial material or NULL to assign materials later.
/// @param[out] p_out_element Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_C3D8Definition(const int64_t *p_connectivity, size_t p_size,
                                                            const torchfea_handle_material_definition *p_material,
                                                            torchfea_handle_element_definition **p_out_element);

/// Defines a C3D10 block with copied connectivity and a shared material.
///
/// @param[in] p_connectivity Required row-major zero-based node indices [count,10].
/// @param[in] p_size Number of indices, count times 10.
/// @param[in] p_material Initial material or NULL to assign materials later.
/// @param[out] p_out_element Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_C3D10Definition(const int64_t *p_connectivity, size_t p_size,
                                                             const torchfea_handle_material_definition *p_material,
                                                             torchfea_handle_element_definition **p_out_element);

/// Defines a C3D15 block with copied connectivity and a shared material.
///
/// @param[in] p_connectivity Required row-major zero-based node indices [count,15].
/// @param[in] p_size Number of indices, count times 15.
/// @param[in] p_material Initial material or NULL to assign materials later.
/// @param[out] p_out_element Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_C3D15Definition(const int64_t *p_connectivity, size_t p_size,
                                                             const torchfea_handle_material_definition *p_material,
                                                             torchfea_handle_element_definition **p_out_element);

/// Defines a C3D20 block with copied connectivity and a shared material.
///
/// @param[in] p_connectivity Required row-major zero-based node indices [count,20].
/// @param[in] p_size Number of indices, count times 20.
/// @param[in] p_material Initial material or NULL to assign materials later.
/// @param[out] p_out_element Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_C3D20Definition(const int64_t *p_connectivity, size_t p_size,
                                                             const torchfea_handle_material_definition *p_material,
                                                             torchfea_handle_element_definition **p_out_element);

/// Copies zero-based int64 connectivity [element,node].
///
/// @param[in] p_element Required live element definition handle.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ElementDefinition_get_connectivity(
    const torchfea_handle_element_definition *p_element, torchfea_handle_tensor **p_out_tensor);

/// Retains the assigned material independently of the element.
///
/// @param[in] p_element Required live element definition handle.
/// @param[in] p_name Material name.
/// @param[out] p_out_material Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ElementDefinition_get_material(
    const torchfea_handle_element_definition *p_element, const char *p_name,
    torchfea_handle_material_definition **p_out_material);

/// Reports the concrete built-in element class for an imported or constructed definition.
///
/// @param[in] p_definition Required live element definition handle.
/// @param[out] p_out_type Required slot. Class name borrowed for the library lifetime, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ElementDefinition_get_type(
    const torchfea_handle_element_definition *p_definition, const char **p_out_type);

/// Releases an owned ElementDefinition handle.
///
/// @param[in] p_handle Owned handle or NULL. Invalid after return.
TORCHFEA_API void torchfea_destroy_ElementDefinition(torchfea_handle_element_definition *p_handle);

/* Part definitions */

/// Defines a source mesh without changing its input nodes.
///
/// @param[in] p_nodes Floating source coordinates [node,3], before order elevation.
/// @param[in] p_order One preserves the source mesh. Values above one promote linear solids to quadratic order.
/// @param[out] p_out_part Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_PartDefinition(const torchfea_handle_tensor *p_nodes, uint8_t p_order,
                                                            torchfea_handle_part_definition **p_out_part);

/// Replaces the source coordinates before assembly construction.
///
/// @param[in,out] p_part Editable part definition.
/// @param[in] p_nodes Floating source coordinates [node,3], before order elevation.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PartDefinition_set_parameters(torchfea_handle_part_definition *p_part,
                                                                             const torchfea_handle_tensor *p_nodes);

/// Copies the original source coordinates [node,3].
///
/// @param[in] p_part Required live part definition handle.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PartDefinition_get_nodes(const torchfea_handle_part_definition *p_part,
                                                                        torchfea_handle_tensor **p_out_tensor);

/// Selects the component element order.
///
/// @param[in,out] p_part Editable part definition.
/// @param[in] p_order One preserves the source mesh. Values above one promote linear solids to quadratic order.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PartDefinition_set_order(torchfea_handle_part_definition *p_part,
                                                                        uint8_t p_order);

/// Reads the requested component element order.
///
/// @param[in] p_part Required live part definition handle.
/// @param[out] p_out_order Required slot. Requested order, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PartDefinition_get_order(const torchfea_handle_part_definition *p_part,
                                                                        uint8_t *p_out_order);

/// Adds or replaces a named solid block. The part retains the block.
///
/// @param[in,out] p_part Editable part definition.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[in] p_element Required live element definition handle.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PartDefinition_set_element(
    torchfea_handle_part_definition *p_part, const char *p_name, const torchfea_handle_element_definition *p_element);

/// Adds or replaces a named node set.
///
/// @param[in,out] p_part Editable part definition.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[in] p_members Zero-based node indices. Copied on input, NULL only for an empty list.
/// @param[in] p_count Number of entries.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PartDefinition_set_node_set(torchfea_handle_part_definition *p_part,
                                                                           const char *p_name, const int64_t *p_members,
                                                                           size_t p_count);

/// Reads the named node set as int64 entries.
///
/// @param[in] p_part Required live part definition handle.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PartDefinition_get_node_set(
    const torchfea_handle_part_definition *p_part, const char *p_name, torchfea_handle_tensor **p_out_tensor);

/// Counts registered element entries.
///
/// @param[in] p_part Required live part definition handle.
/// @param[out] p_out_count Required slot. Entry count, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_PartDefinition_get_element_count(const torchfea_handle_part_definition *p_part, size_t *p_out_count);

/// Reads a registered element name.
///
/// @param[in] p_part Required live part definition handle.
/// @param[in] p_index Zero-based index in map order.
/// @param[out] p_out_name Required slot. Borrowed until mutation or destruction of the definition, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PartDefinition_get_element_name(
    const torchfea_handle_part_definition *p_part, size_t p_index, const char **p_out_name);

/// Counts registered node set entries.
///
/// @param[in] p_part Required live part definition handle.
/// @param[out] p_out_count Required slot. Entry count, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_PartDefinition_get_node_set_count(const torchfea_handle_part_definition *p_part, size_t *p_out_count);

/// Reads a registered node set name.
///
/// @param[in] p_part Required live part definition handle.
/// @param[in] p_index Zero-based index in map order.
/// @param[out] p_out_name Required slot. Borrowed until mutation or destruction of the definition, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PartDefinition_get_node_set_name(
    const torchfea_handle_part_definition *p_part, size_t p_index, const char **p_out_name);

/// Counts registered surface entries.
///
/// @param[in] p_part Required live part definition handle.
/// @param[out] p_out_count Required slot. Entry count, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_PartDefinition_get_surface_count(const torchfea_handle_part_definition *p_part, size_t *p_out_count);

/// Reads a registered surface name.
///
/// @param[in] p_part Required live part definition handle.
/// @param[in] p_index Zero-based index in map order.
/// @param[out] p_out_name Required slot. Borrowed until mutation or destruction of the definition, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PartDefinition_get_surface_name(
    const torchfea_handle_part_definition *p_part, size_t p_index, const char **p_out_name);

/// Retains an immutable element block independently of the part.
///
/// @param[in] p_part Required live part definition handle.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_element Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_PartDefinition_get_element(const torchfea_handle_part_definition *p_part, const char *p_name,
                                             torchfea_handle_element_definition **p_out_element);

/// Assigns a law before sharing the block with a part.
/// @param[in] p_element Live element definition handle.
/// @param[in] p_material Live material definition handle.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[in] p_restricted Nonzero for an explicit region, zero for all rows.
/// @param[in] p_rows Zero-based local element rows.
/// @param[in] p_count Number of rows.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ElementDefinition_add_material(
    torchfea_handle_element_definition *p_element, const torchfea_handle_material_definition *p_material,
    const char *p_name, int32_t p_restricted, const int64_t *p_rows, size_t p_count);

/// Counts all material assignments.
/// @param[in] p_element Live element definition handle.
/// @param[out] p_out_count Number of entries.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ElementDefinition_get_material_count(
    const torchfea_handle_element_definition *p_element, size_t *p_out_count);

/// Reads a material name.
/// @param[in] p_element Live element definition handle.
/// @param[in] p_index Zero-based entry index.
/// @param[out] p_out_name Name borrowed until mutation or destruction.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ElementDefinition_get_material_name(
    const torchfea_handle_element_definition *p_element, size_t p_index, const char **p_out_name);

/// Reads a region, returning NULL for a whole-block material.
/// @param[in] p_element Live element definition handle.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_tensor Owned tensor on success.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ElementDefinition_get_material_indices(
    const torchfea_handle_element_definition *p_element, const char *p_name, torchfea_handle_tensor **p_out_tensor);

/// Creates an empty face selection.
/// @param[out] p_out_surface Owned surface definition.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_SurfaceDefinition(torchfea_handle_surface_definition **p_out_surface);

/// Appends a group of local faces.
/// @param[in] p_surface Live surface definition handle.
/// @param[in] p_block Name of the element block.
/// @param[in] p_rows Zero-based local element rows.
/// @param[in] p_count Number of rows.
/// @param[in] p_face Zero-based local face number.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_SurfaceDefinition_add_group(torchfea_handle_surface_definition *p_surface, const char *p_block,
                                              const int64_t *p_rows, size_t p_count, int64_t p_face);

/// Counts face groups.
/// @param[in] p_surface Live surface definition handle.
/// @param[out] p_out_count Number of entries.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SurfaceDefinition_get_group_count(
    const torchfea_handle_surface_definition *p_surface, size_t *p_out_count);

/// Reads the selected block name.
/// @param[in] p_surface Live surface definition handle.
/// @param[in] p_index Zero-based entry index.
/// @param[out] p_out_name Name borrowed until mutation or destruction.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SurfaceDefinition_get_element_name(
    const torchfea_handle_surface_definition *p_surface, size_t p_index, const char **p_out_name);

/// Reads the selected local rows.
/// @param[in] p_surface Live surface definition handle.
/// @param[in] p_index Zero-based entry index.
/// @param[out] p_out_tensor Owned tensor on success.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SurfaceDefinition_get_indices(
    const torchfea_handle_surface_definition *p_surface, size_t p_index, torchfea_handle_tensor **p_out_tensor);

/// Reads the local face number.
/// @param[in] p_surface Live surface definition handle.
/// @param[in] p_index Zero-based entry index.
/// @param[out] p_out_face Zero-based face.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SurfaceDefinition_get_face(
    const torchfea_handle_surface_definition *p_surface, size_t p_index, int64_t *p_out_face);

/// Stores an independent surface selection.
/// @param[in] p_part Live part definition handle.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[in] p_surface Live surface definition handle.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PartDefinition_set_surface(
    torchfea_handle_part_definition *p_part, const char *p_name, const torchfea_handle_surface_definition *p_surface);

/// Copies a named surface selection.
/// @param[in] p_part Live part definition handle.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_surface Owned surface definition.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_PartDefinition_get_surface(const torchfea_handle_part_definition *p_part, const char *p_name,
                                             torchfea_handle_surface_definition **p_out_surface);

/// Borrows the named surface from a working part.
/// @param[in] p_part Live part handle.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_view Borrowed surface.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Part_get_surface(torchfea_handle_part *p_part, const char *p_name,
                                                                torchfea_handle_surface **p_out_view);

/// Borrows a read-only surface from a Part view.
/// @param[in] p_part Live parent, including a read-only objective view.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_view Borrowed until the parent view expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Part_get_const_surface(const torchfea_handle_part *p_part,
                                                                      const char *p_name,
                                                                      const torchfea_handle_surface **p_out_view);

/// Copies the working face selections, including the generated part exterior.
/// @param[in] p_surface Live Surface handle.
/// @param[out] p_out_surface Owned surface definition.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Surface_get_definition(
    const torchfea_handle_surface *p_surface, torchfea_handle_surface_definition **p_out_surface);

/// Triangulates the named surface before geometry preparation.
/// @param[in] p_surface Live Surface handle.
/// @param[out] p_out_tensor Owned int64 CPU tensor [triangle,3] of part-local nodes.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Surface_get_triangle_mesh(const torchfea_handle_surface *p_surface,
                                                                         torchfea_handle_tensor **p_out_tensor);

/// Counts interpolation families on the device.
/// @param[in] p_component Live surface component handle.
/// @param[out] p_out_count Number of entries.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Surface_get_group_count(const torchfea_handle_surface *p_component,
                                                                       size_t *p_out_count);

/// Copies the connectivity of one interpolation family.
/// @param[in] p_component Live surface component handle.
/// @param[in] p_index Zero-based entry index.
/// @param[out] p_out_tensor Owned tensor on success.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Surface_get_connectivity(const torchfea_handle_surface *p_component,
                                                                        size_t p_index,
                                                                        torchfea_handle_tensor **p_out_tensor);

/// Copies the normals of one interpolation family.
/// @param[in] p_component Live surface component handle.
/// @param[in] p_index Zero-based entry index.
/// @param[out] p_out_tensor Owned tensor on success.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Surface_get_normals(const torchfea_handle_surface *p_component,
                                                                   size_t p_index,
                                                                   torchfea_handle_tensor **p_out_tensor);

/// Copies the points of one interpolation family.
/// @param[in] p_component Live surface component handle.
/// @param[in] p_index Zero-based entry index.
/// @param[out] p_out_tensor Owned tensor on success.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Surface_get_points(const torchfea_handle_surface *p_component,
                                                                  size_t p_index,
                                                                  torchfea_handle_tensor **p_out_tensor);

/// Copies the weights of one interpolation family.
/// @param[in] p_component Live surface component handle.
/// @param[in] p_index Zero-based entry index.
/// @param[out] p_out_tensor Owned tensor on success.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Surface_get_weights(const torchfea_handle_surface *p_component,
                                                                   size_t p_index,
                                                                   torchfea_handle_tensor **p_out_tensor);

/// Copies the jacobian of one interpolation family.
/// @param[in] p_component Live surface component handle.
/// @param[in] p_index Zero-based entry index.
/// @param[out] p_out_tensor Owned tensor on success.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Surface_get_jacobian(const torchfea_handle_surface *p_component,
                                                                    size_t p_index,
                                                                    torchfea_handle_tensor **p_out_tensor);

/// Copies the det jacobian of one interpolation family.
/// @param[in] p_component Live surface component handle.
/// @param[in] p_index Zero-based entry index.
/// @param[out] p_out_tensor Owned tensor on success.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Surface_get_det_jacobian(const torchfea_handle_surface *p_component,
                                                                        size_t p_index,
                                                                        torchfea_handle_tensor **p_out_tensor);

/// Releases a surface definition.
/// @param[in] p_handle Owned surface handle or NULL.
TORCHFEA_API void torchfea_destroy_SurfaceDefinition(torchfea_handle_surface_definition *p_handle);

/// Releases an owned PartDefinition handle.
///
/// @param[in] p_handle Owned handle or NULL. Invalid after return.
TORCHFEA_API void torchfea_destroy_PartDefinition(torchfea_handle_part_definition *p_handle);

/* Placement, boundary and constraint definitions */

/// Places a named part in the assembly.
///
/// @param[in] p_part_name Required part name.
/// @param[in] p_translation Translation [3] or NULL for zero.
/// @param[in] p_rotation Rotation vector [3] in radians or NULL for zero.
/// @param[out] p_out_instance Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_InstanceDefinition(const char *p_part_name,
                                                                const torchfea_handle_tensor *p_translation,
                                                                const torchfea_handle_tensor *p_rotation,
                                                                torchfea_handle_instance_definition **p_out_instance);

/// Reads the name of the source part.
///
/// @param[in] p_instance Required live instance definition handle.
/// @param[out] p_out_name Required slot. Borrowed until handle destruction, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_InstanceDefinition_get_part_name(
    const torchfea_handle_instance_definition *p_instance, const char **p_out_name);

/// Reads translation from InstanceDefinition.
///
/// @param[in] p_definition Live instance definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor or NULL for an unset field, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_InstanceDefinition_get_translation(
    const torchfea_handle_instance_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads rotation from InstanceDefinition.
///
/// @param[in] p_definition Live instance definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor or NULL for an unset field, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_InstanceDefinition_get_rotation(
    const torchfea_handle_instance_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Releases an owned InstanceDefinition handle.
///
/// @param[in] p_handle Owned handle or NULL. Invalid after return.
TORCHFEA_API void torchfea_destroy_InstanceDefinition(torchfea_handle_instance_definition *p_handle);

/// Defines a reference point with six full coordinates.
///
/// @param[in] p_node Reference coordinates [3].
/// @param[out] p_out_point Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_ReferencePointDefinition(
    const torchfea_handle_tensor *p_node, torchfea_handle_reference_point_definition **p_out_point);

/// Copies the initial position [3].
///
/// @param[in] p_point Required live reference point definition handle.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ReferencePointDefinition_get_node(
    const torchfea_handle_reference_point_definition *p_point, torchfea_handle_tensor **p_out_tensor);

/// Releases an owned ReferencePointDefinition handle.
///
/// @param[in] p_handle Owned handle or NULL. Invalid after return.
TORCHFEA_API void torchfea_destroy_ReferencePointDefinition(torchfea_handle_reference_point_definition *p_handle);

/// Defines the targets and topology of BoundaryCondition.
///
/// @param[in] p_instance_name Required instance name.
/// @param[in] p_node_set_name Required node set name.
/// @param[in] p_components Fixed components in [0,2]. Copied on input, NULL only for an empty list.
/// @param[in] p_count Number of entries.
/// @param[out] p_out_definition Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_BoundaryConditionDefinition(
    const char *p_instance_name, const char *p_node_set_name, const int64_t *p_components, size_t p_count,
    torchfea_handle_boundary_definition **p_out_definition);

/// Defines the targets and topology of BoundaryConditionRp.
///
/// @param[in] p_rp_name Required rp name.
/// @param[in] p_components Fixed components in [0,5]. Copied on input, NULL only for an empty list.
/// @param[in] p_count Number of entries.
/// @param[out] p_out_definition Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_create_BoundaryConditionRpDefinition(const char *p_rp_name, const int64_t *p_components, size_t p_count,
                                              torchfea_handle_boundary_definition **p_out_definition);

/// Reports the concrete built-in boundary class for an imported or constructed definition.
///
/// @param[in] p_definition Required live boundary definition handle.
/// @param[out] p_out_type Required slot. Class name borrowed for the library lifetime, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_BoundaryDefinition_get_type(
    const torchfea_handle_boundary_definition *p_definition, const char **p_out_type);

/// Reads instance name from BoundaryConditionDefinition.
///
/// @param[in] p_definition Live boundary definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_BoundaryConditionDefinition_get_instance_name(
    const torchfea_handle_boundary_definition *p_definition, const char **p_out_value);

/// Reads node set name from BoundaryConditionDefinition.
///
/// @param[in] p_definition Live boundary definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_BoundaryConditionDefinition_get_node_set_name(
    const torchfea_handle_boundary_definition *p_definition, const char **p_out_value);

/// Reads components from BoundaryConditionDefinition.
///
/// @param[in] p_definition Live boundary definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_BoundaryConditionDefinition_get_components(
    const torchfea_handle_boundary_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Reads rp name from BoundaryConditionRpDefinition.
///
/// @param[in] p_definition Live boundary definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_BoundaryConditionRpDefinition_get_rp_name(
    const torchfea_handle_boundary_definition *p_definition, const char **p_out_value);

/// Reads components from BoundaryConditionRpDefinition.
///
/// @param[in] p_definition Live boundary definition handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_BoundaryConditionRpDefinition_get_components(
    const torchfea_handle_boundary_definition *p_definition, torchfea_handle_tensor **p_out_value);

/// Releases an owned BoundaryDefinition handle.
///
/// @param[in] p_handle Owned handle or NULL. Invalid after return.
TORCHFEA_API void torchfea_destroy_BoundaryDefinition(torchfea_handle_boundary_definition *p_handle);

/// Defines the targets and topology of Couple.
///
/// @param[in] p_instance_name Required instance name.
/// @param[in] p_node_set_name Required node set name.
/// @param[in] p_rp_name Required rp name.
/// @param[out] p_out_definition Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_CoupleDefinition(const char *p_instance_name, const char *p_node_set_name,
                                                              const char *p_rp_name,
                                                              torchfea_handle_constraint_definition **p_out_definition);

/// Reads instance name from CoupleDefinition.
///
/// @param[in] p_definition Live constraint definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_CoupleDefinition_get_instance_name(
    const torchfea_handle_constraint_definition *p_definition, const char **p_out_value);

/// Reads node set name from CoupleDefinition.
///
/// @param[in] p_definition Live constraint definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_CoupleDefinition_get_node_set_name(
    const torchfea_handle_constraint_definition *p_definition, const char **p_out_value);

/// Reads rp name from CoupleDefinition.
///
/// @param[in] p_definition Live constraint definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_CoupleDefinition_get_rp_name(
    const torchfea_handle_constraint_definition *p_definition, const char **p_out_value);

/// Releases an owned ConstraintDefinition handle.
///
/// @param[in] p_handle Owned handle or NULL. Invalid after return.
TORCHFEA_API void torchfea_destroy_ConstraintDefinition(torchfea_handle_constraint_definition *p_handle);

/* Load definitions */

/// Defines the targets and topology of Pressure.
///
/// @param[in] p_instance_name Required instance name.
/// @param[in] p_surface_name Required surface name.
/// @param[out] p_out_definition Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_PressureDefinition(const char *p_instance_name, const char *p_surface_name,
                                                                torchfea_handle_load_definition **p_out_definition);

/// Defines the targets and topology of ConcentrateForce.
///
/// @param[in] p_rp_name Required rp name.
/// @param[out] p_out_definition Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_create_ConcentrateForceDefinition(const char *p_rp_name, torchfea_handle_load_definition **p_out_definition);

/// Defines the targets and topology of Moment.
///
/// @param[in] p_rp_name Required rp name.
/// @param[out] p_out_definition Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_MomentDefinition(const char *p_rp_name,
                                                              torchfea_handle_load_definition **p_out_definition);

/// Defines the targets and topology of BodyForce.
///
/// @param[in] p_instance_name Required instance name.
/// @param[in] p_element_name Required element name.
/// @param[out] p_out_definition Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_BodyForceDefinition(const char *p_instance_name,
                                                                 const char *p_element_name,
                                                                 torchfea_handle_load_definition **p_out_definition);

/// Defines the targets and topology of PenaltyDof.
///
/// @param[in] p_obj_name Required obj name.
/// @param[in] p_local_dof Zero-based local full coordinate.
/// @param[in] p_obj_type Target type instance, rp or auto. NULL selects auto.
/// @param[out] p_out_definition Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_PenaltyDofDefinition(const char *p_obj_name, int64_t p_local_dof,
                                                                  const char *p_obj_type,
                                                                  torchfea_handle_load_definition **p_out_definition);

/// Defines the targets and topology of SpringRpRp.
///
/// @param[in] p_rp_name1 Required rp name1.
/// @param[in] p_rp_name2 Required rp name2.
/// @param[out] p_out_definition Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_SpringRpRpDefinition(const char *p_rp_name1, const char *p_rp_name2,
                                                                  torchfea_handle_load_definition **p_out_definition);

/// Defines the targets and topology of SpringRpPoint.
///
/// @param[in] p_rp_name Required rp name.
/// @param[out] p_out_definition Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_create_SpringRpPointDefinition(const char *p_rp_name, torchfea_handle_load_definition **p_out_definition);

/// Defines the targets and topology of SphericalJoint.
///
/// @param[in] p_rp_name1 Required rp name1.
/// @param[in] p_rp_name2 Required rp name2.
/// @param[out] p_out_definition Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_SphericalJointDefinition(
    const char *p_rp_name1, const char *p_rp_name2, torchfea_handle_load_definition **p_out_definition);

/// Defines the targets and topology of SingleDoFJoint.
///
/// @param[in] p_rp_name1 Required rp name1.
/// @param[in] p_rp_name2 Required rp name2.
/// @param[out] p_out_definition Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_SingleDoFJointDefinition(
    const char *p_rp_name1, const char *p_rp_name2, torchfea_handle_load_definition **p_out_definition);

/// Defines the targets and topology of Contact.
///
/// @param[in] p_instance_name1 Required instance name1.
/// @param[in] p_instance_name2 Required instance name2.
/// @param[in] p_surface_name1 Required surface name1.
/// @param[in] p_surface_name2 Required surface name2.
/// @param[in] p_mesh_size Search padding, normally 1.
/// @param[in] p_pair_batch_size Maximum active pairs per batch, normally 256.
/// @param[out] p_out_definition Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_ContactDefinition(const char *p_instance_name1,
                                                               const char *p_instance_name2,
                                                               const char *p_surface_name1, const char *p_surface_name2,
                                                               double p_mesh_size, int64_t p_pair_batch_size,
                                                               torchfea_handle_load_definition **p_out_definition);

/// Defines the targets and topology of ContactSelf.
///
/// @param[in] p_instance_name Required instance name.
/// @param[in] p_surface_name Required surface name.
/// @param[in] p_ignore_min_normal Lower normal cutoff, normally 0.5.
/// @param[in] p_ignore_max_normal Upper normal cutoff, normally 1.5.
/// @param[in] p_initial_detect_ratio Search distance multiplier, normally 1.5.
/// @param[in] p_mesh_size Search padding, normally 1.
/// @param[in] p_pair_batch_size Maximum active pairs per batch, normally 256.
/// @param[out] p_out_definition Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_ContactSelfDefinition(
    const char *p_instance_name, const char *p_surface_name, double p_ignore_min_normal, double p_ignore_max_normal,
    double p_initial_detect_ratio, double p_mesh_size, int64_t p_pair_batch_size,
    torchfea_handle_load_definition **p_out_definition);

/// Reports the concrete built-in load class for an imported or constructed definition.
///
/// @param[in] p_definition Required live load definition handle.
/// @param[out] p_out_type Required slot. Class name borrowed for the library lifetime, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_LoadDefinition_get_type(const torchfea_handle_load_definition *p_definition, const char **p_out_type);

/// Reads instance name from PressureDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PressureDefinition_get_instance_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads surface name from PressureDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PressureDefinition_get_surface_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads rp name from ConcentrateForceDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ConcentrateForceDefinition_get_rp_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads rp name from MomentDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_MomentDefinition_get_rp_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads instance name from BodyForceDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_BodyForceDefinition_get_instance_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads element name from BodyForceDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_BodyForceDefinition_get_element_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads obj name from PenaltyDofDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PenaltyDofDefinition_get_obj_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads local dof from PenaltyDofDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Value, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PenaltyDofDefinition_get_local_dof(
    const torchfea_handle_load_definition *p_definition, int64_t *p_out_value);

/// Reads obj type from PenaltyDofDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PenaltyDofDefinition_get_obj_type(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads rp name1 from SpringRpRpDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SpringRpRpDefinition_get_rp_name1(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads rp name2 from SpringRpRpDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SpringRpRpDefinition_get_rp_name2(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads rp name from SpringRpPointDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SpringRpPointDefinition_get_rp_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads rp name1 from SphericalJointDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SphericalJointDefinition_get_rp_name1(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads rp name2 from SphericalJointDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SphericalJointDefinition_get_rp_name2(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads rp name1 from SingleDoFJointDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SingleDoFJointDefinition_get_rp_name1(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads rp name2 from SingleDoFJointDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SingleDoFJointDefinition_get_rp_name2(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads instance name1 from ContactDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ContactDefinition_get_instance_name1(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads instance name2 from ContactDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ContactDefinition_get_instance_name2(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads surface name1 from ContactDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ContactDefinition_get_surface_name1(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads surface name2 from ContactDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ContactDefinition_get_surface_name2(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads mesh size from ContactDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Value, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ContactDefinition_get_mesh_size(
    const torchfea_handle_load_definition *p_definition, double *p_out_value);

/// Reads pair batch size from ContactDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Value, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ContactDefinition_get_pair_batch_size(
    const torchfea_handle_load_definition *p_definition, int64_t *p_out_value);

/// Reads instance name from ContactSelfDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ContactSelfDefinition_get_instance_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads surface name from ContactSelfDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ContactSelfDefinition_get_surface_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value);

/// Reads ignore min normal from ContactSelfDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Value, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ContactSelfDefinition_get_ignore_min_normal(
    const torchfea_handle_load_definition *p_definition, double *p_out_value);

/// Reads ignore max normal from ContactSelfDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Value, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ContactSelfDefinition_get_ignore_max_normal(
    const torchfea_handle_load_definition *p_definition, double *p_out_value);

/// Reads initial detect ratio from ContactSelfDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Value, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ContactSelfDefinition_get_initial_detect_ratio(
    const torchfea_handle_load_definition *p_definition, double *p_out_value);

/// Reads mesh size from ContactSelfDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Value, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ContactSelfDefinition_get_mesh_size(
    const torchfea_handle_load_definition *p_definition, double *p_out_value);

/// Reads pair batch size from ContactSelfDefinition.
///
/// @param[in] p_definition Live load definition handle.
/// @param[out] p_out_value Required slot. Value, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ContactSelfDefinition_get_pair_batch_size(
    const torchfea_handle_load_definition *p_definition, int64_t *p_out_value);

/// Releases an owned LoadDefinition handle.
///
/// @param[in] p_handle Owned handle or NULL. Invalid after return.
TORCHFEA_API void torchfea_destroy_LoadDefinition(torchfea_handle_load_definition *p_handle);

/* Assembly definitions */

/// Creates an empty assembly definition.
///
/// @param[out] p_out_definition Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_AssemblyDefinition(torchfea_handle_assembly_definition **p_out_definition);

/// Replaces the definition tree with another tree of immutable children.
/// @param[in,out] p_definition Editable target definition.
/// @param[in] p_source Source inputs, including any differentiable tensor fields.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_assign(
    torchfea_handle_assembly_definition *p_definition, const torchfea_handle_assembly_definition *p_source);

/// Replaces reference coordinates in a named part definition.
/// @param[in,out] p_definition Editable assembly definition.
/// @param[in] p_name Part name.
/// @param[in] p_nodes Floating reference coordinates [node,3].
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_set_part_parameters(
    torchfea_handle_assembly_definition *p_definition, const char *p_name, const torchfea_handle_tensor *p_nodes);

/// Computes the identity of a model from its persistent inputs.
/// @param[in] p_definition Source definition.
/// @param[out] p_out_hash Borrowed string valid until the next definition hash query on this thread.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_get_model_hash(
    const torchfea_handle_assembly_definition *p_definition, const char **p_out_hash);

/// Counts the registered load targets.
///
/// @param[in] p_definition Live assembly definition, owned or borrowed.
/// @param[out] p_out_count Required slot. Load count, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_get_load_count(
    const torchfea_handle_assembly_definition *p_definition, size_t *p_out_count);

/// Reads a registered load name in map order.
///
/// @param[in] p_definition Live assembly definition, owned or borrowed.
/// @param[in] p_index Zero-based load index.
/// @param[out] p_out_name Required slot. Borrowed until definition mutation or destruction, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_get_load_name(
    const torchfea_handle_assembly_definition *p_definition, size_t p_index, const char **p_out_name);

/// Copies an assembly for editing, sharing immutable child definitions.
///
/// @param[in] p_definition Required live assembly definition handle.
/// @param[out] p_out_definition Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_clone(
    const torchfea_handle_assembly_definition *p_definition, torchfea_handle_assembly_definition **p_out_definition);

/// Counts registered part entries.
///
/// @param[in] p_definition Required live assembly definition handle.
/// @param[out] p_out_count Required slot. Entry count, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_get_part_count(
    const torchfea_handle_assembly_definition *p_definition, size_t *p_out_count);

/// Reads a registered part name.
///
/// @param[in] p_definition Required live assembly definition handle.
/// @param[in] p_index Zero-based index in map order.
/// @param[out] p_out_name Required slot. Borrowed until mutation or destruction of the definition, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_get_part_name(
    const torchfea_handle_assembly_definition *p_definition, size_t p_index, const char **p_out_name);

/// Adds or replaces a named part. The child handle can then be released.
///
/// @param[in,out] p_definition Owned, editable assembly definition.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[in] p_child Required live part definition handle.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_AssemblyDefinition_set_part(torchfea_handle_assembly_definition *p_definition, const char *p_name,
                                              const torchfea_handle_part_definition *p_child);

/// Retains the named part definition independently of the assembly.
///
/// @param[in] p_definition Required live assembly definition handle.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_child Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_AssemblyDefinition_get_part(const torchfea_handle_assembly_definition *p_definition,
                                              const char *p_name, torchfea_handle_part_definition **p_out_child);

/// Counts registered instance entries.
///
/// @param[in] p_definition Required live assembly definition handle.
/// @param[out] p_out_count Required slot. Entry count, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_get_instance_count(
    const torchfea_handle_assembly_definition *p_definition, size_t *p_out_count);

/// Reads a registered instance name.
///
/// @param[in] p_definition Required live assembly definition handle.
/// @param[in] p_index Zero-based index in map order.
/// @param[out] p_out_name Required slot. Borrowed until mutation or destruction of the definition, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_get_instance_name(
    const torchfea_handle_assembly_definition *p_definition, size_t p_index, const char **p_out_name);

/// Adds or replaces a named instance. The child handle can then be released.
///
/// @param[in,out] p_definition Owned, editable assembly definition.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[in] p_child Required live instance definition handle.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_AssemblyDefinition_set_instance(torchfea_handle_assembly_definition *p_definition, const char *p_name,
                                                  const torchfea_handle_instance_definition *p_child);

/// Retains the named instance definition independently of the assembly.
///
/// @param[in] p_definition Required live assembly definition handle.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_child Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_get_instance(
    const torchfea_handle_assembly_definition *p_definition, const char *p_name,
    torchfea_handle_instance_definition **p_out_child);

/// Counts registered reference point entries.
///
/// @param[in] p_definition Required live assembly definition handle.
/// @param[out] p_out_count Required slot. Entry count, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_get_reference_point_count(
    const torchfea_handle_assembly_definition *p_definition, size_t *p_out_count);

/// Reads a registered reference point name.
///
/// @param[in] p_definition Required live assembly definition handle.
/// @param[in] p_index Zero-based index in map order.
/// @param[out] p_out_name Required slot. Borrowed until mutation or destruction of the definition, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_get_reference_point_name(
    const torchfea_handle_assembly_definition *p_definition, size_t p_index, const char **p_out_name);

/// Adds or replaces a named reference point. The child handle can then be released.
///
/// @param[in,out] p_definition Owned, editable assembly definition.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[in] p_child Required live reference point definition handle.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_set_reference_point(
    torchfea_handle_assembly_definition *p_definition, const char *p_name,
    const torchfea_handle_reference_point_definition *p_child);

/// Retains the named reference point definition independently of the assembly.
///
/// @param[in] p_definition Required live assembly definition handle.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_child Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_get_reference_point(
    const torchfea_handle_assembly_definition *p_definition, const char *p_name,
    torchfea_handle_reference_point_definition **p_out_child);

/// Counts registered constraint entries.
///
/// @param[in] p_definition Required live assembly definition handle.
/// @param[out] p_out_count Required slot. Entry count, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_get_constraint_count(
    const torchfea_handle_assembly_definition *p_definition, size_t *p_out_count);

/// Reads a registered constraint name.
///
/// @param[in] p_definition Required live assembly definition handle.
/// @param[in] p_index Zero-based index in map order.
/// @param[out] p_out_name Required slot. Borrowed until mutation or destruction of the definition, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_get_constraint_name(
    const torchfea_handle_assembly_definition *p_definition, size_t p_index, const char **p_out_name);

/// Adds or replaces a named constraint. The child handle can then be released.
///
/// @param[in,out] p_definition Owned, editable assembly definition.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[in] p_child Required live constraint definition handle.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_set_constraint(
    torchfea_handle_assembly_definition *p_definition, const char *p_name,
    const torchfea_handle_constraint_definition *p_child);

/// Retains the named constraint definition independently of the assembly.
///
/// @param[in] p_definition Required live assembly definition handle.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_child Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_get_constraint(
    const torchfea_handle_assembly_definition *p_definition, const char *p_name,
    torchfea_handle_constraint_definition **p_out_child);

/// Counts registered boundary entries.
///
/// @param[in] p_definition Required live assembly definition handle.
/// @param[out] p_out_count Required slot. Entry count, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_get_boundary_count(
    const torchfea_handle_assembly_definition *p_definition, size_t *p_out_count);

/// Reads a registered boundary name.
///
/// @param[in] p_definition Required live assembly definition handle.
/// @param[in] p_index Zero-based index in map order.
/// @param[out] p_out_name Required slot. Borrowed until mutation or destruction of the definition, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_get_boundary_name(
    const torchfea_handle_assembly_definition *p_definition, size_t p_index, const char **p_out_name);

/// Adds or replaces a named boundary. The child handle can then be released.
///
/// @param[in,out] p_definition Owned, editable assembly definition.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[in] p_child Required live boundary definition handle.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_AssemblyDefinition_set_boundary(torchfea_handle_assembly_definition *p_definition, const char *p_name,
                                                  const torchfea_handle_boundary_definition *p_child);

/// Retains the named boundary definition independently of the assembly.
///
/// @param[in] p_definition Required live assembly definition handle.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_child Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_AssemblyDefinition_get_boundary(
    const torchfea_handle_assembly_definition *p_definition, const char *p_name,
    torchfea_handle_boundary_definition **p_out_child);

/// Adds or replaces a named load. The child handle can then be released.
///
/// @param[in,out] p_definition Owned, editable assembly definition.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[in] p_child Required live load definition handle.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_AssemblyDefinition_set_load(torchfea_handle_assembly_definition *p_definition, const char *p_name,
                                              const torchfea_handle_load_definition *p_child);

/// Retains the named load definition independently of the assembly.
///
/// @param[in] p_definition Required live assembly definition handle.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_child Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_AssemblyDefinition_get_load(const torchfea_handle_assembly_definition *p_definition,
                                              const char *p_name, torchfea_handle_load_definition **p_out_child);

/// Releases an owned AssemblyDefinition handle.
///
/// @param[in] p_handle Owned handle or NULL. Invalid after return.
TORCHFEA_API void torchfea_destroy_AssemblyDefinition(torchfea_handle_assembly_definition *p_handle);

/* Controller and static options */

/// Reads the native solver defaults, with zero explicit worker devices.
///
/// @param[out] p_out_options Required destination, zeroed on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticOptions_get_defaults(torchfea_static_options *p_out_options);

/// Creates a fresh controller from an existing definition without its steps or results.
///
/// @param[in] p_definition Live assembly definition, owned or borrowed.
/// @param[in] p_options Options to copy or NULL for native defaults.
/// @param[out] p_out_controller Required slot. Owned FEAController on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_FEAController(const torchfea_handle_assembly_definition *p_definition,
                                                           const torchfea_static_options *p_options,
                                                           torchfea_handle_fea_controller **p_out_controller);

/// Imports a legacy NPZ model as an editable controller with one root step named "legacy".
///
/// @param[in] p_path Required UTF-8 path to a Python or C++ model archive.
/// @param[in] p_devices Worker device names, NULL for zero entries.
/// @param[in] p_count Number of names. Zero selects one CPU worker.
/// @param[out] p_out_controller Required slot. Owned FEAController on success, NULL on failure.
/// @return TORCHFEA_OK on success, TORCHFEA_RUNTIME_ERROR if compatibility support is disabled,
///         or another error status on failure.
TORCHFEA_API torchfea_status
torchfea_function_Compat_load_legacy_model(const char *p_path, const char *const *p_devices, size_t p_count,
                                           torchfea_handle_fea_controller **p_out_controller);

/// Restores the model definition, solver options and complete work-condition tree.
///
/// @param[in] p_path Required UTF-8 file path.
/// @param[in] p_devices Replacement device names, NULL for zero entries.
/// @param[in] p_count Number of names. Zero keeps saved devices.
/// @param[out] p_out_controller Required slot. Owned FEAController on success, NULL on failure.
/// @return TORCHFEA_OK on success, TORCHFEA_IO_ERROR for an unknown model or load type, or another error status.
TORCHFEA_API torchfea_status
torchfea_function_FEAController_load_model(const char *p_path, const char *const *p_devices, size_t p_count,
                                           torchfea_handle_fea_controller **p_out_controller);

/// Saves the model definition, solver options, ordered steps, parent links and load parameters in one archive.
///
/// @param[in] p_controller Required FEAController handle.
/// @param[in] p_path Required UTF-8 file path.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_FEAController_save_model(const torchfea_handle_fea_controller *p_controller, const char *p_path);

/// Replaces the solver, dropping all steps and invalidating solver views.
///
/// @param[in] p_controller Required FEAController handle.
/// @param[in] p_options Options to copy or NULL for native defaults.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_FEAController_set_solver(torchfea_handle_fea_controller *p_controller,
                                                                        const torchfea_static_options *p_options);

/// Reads the persistent definition.
///
/// @param[in] p_controller Required FEAController handle.
/// @param[out] p_out_definition Required slot. Borrowed until controller destruction, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_FEAController_get_definition(
    const torchfea_handle_fea_controller *p_controller, const torchfea_handle_assembly_definition **p_out_definition);

/// Accesses the current solver.
///
/// @param[in] p_controller Required FEAController handle.
/// @param[out] p_out_solver Required slot. Borrowed until solver replacement or controller destruction, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_FEAController_get_solver(
    torchfea_handle_fea_controller *p_controller, torchfea_handle_static_implicit_solver **p_out_solver);

/// Accesses the most recently built assembly.
///
/// @param[in] p_controller Required FEAController handle.
/// @param[out] p_out_assembly Required slot. Borrowed until the next initialization or destruction, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_FEAController_get_assembly(torchfea_handle_fea_controller *p_controller,
                                                                          torchfea_handle_assembly **p_out_assembly);

/// Rebuilds the CPU model and numbers coordinates, invalidating previous assembly views.
///
/// @param[in] p_controller Required FEAController handle.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_FEAController_initialize(torchfea_handle_fea_controller *p_controller);

/// Reuses the initialized assembly or initializes it on first solve. Runs the step tree. Inspect each result for convergence.
/// Releases temporary device copies on exit. Geometry-dependent field evaluation requires explicit CPU preparation.
///
/// @param[in] p_controller Required FEAController handle.
/// @param[in] p_gc0 Optional initial GC vector, NULL for zero.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_FEAController_solve(torchfea_handle_fea_controller *p_controller,
                                                                   const torchfea_handle_tensor *p_gc0);

/// Solves with per-root initial displacements. Missing roots use zero.
/// Releases temporary device copies on exit. Geometry-dependent field evaluation requires explicit CPU preparation.
/// @param[in,out] p_controller Controller whose working assembly will be solved.
/// @param[in] p_names Unique root names, in the same order as p_values.
/// @param[in] p_values Borrowed float64 displacement vectors.
/// @param[in] p_count Number of pairs. Both arrays may be NULL for zero entries.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_FEAController_solve_with_initial_gc(
    torchfea_handle_fea_controller *p_controller, const char *const *p_names,
    const torchfea_handle_tensor *const *p_values, size_t p_count);

/// Checks whether the working assembly has been built.
///
/// @param[in] p_controller Required live fea controller handle.
/// @param[out] p_out_built Required slot. One when built, zero otherwise or on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_FEAController_has_assembly(const torchfea_handle_fea_controller *p_controller, int32_t *p_out_built);

/// Releases an owned FEAController handle.
/// @param[in] p_handle Owned handle or NULL. Invalid after return.
TORCHFEA_API void torchfea_destroy_FEAController(torchfea_handle_fea_controller *p_handle);

/* Work conditions and load parameters */

/// Creates an empty named work condition.
///
/// @param[in] p_name Required nonempty registered name.
/// @param[out] p_out_step Required slot. Owned WorkCondition on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_WorkCondition(const char *p_name,
                                                           torchfea_handle_work_condition **p_out_step);

/// Adds or replaces the named load target, retaining a shared reference.
///
/// @param[in] p_step Required WorkCondition handle.
/// @param[in] p_name Required nonempty registered name.
/// @param[in] p_parameters Required load inputs. Caller retains the handle.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_WorkCondition_set_load_parameters(
    torchfea_handle_work_condition *p_step, const char *p_name, const torchfea_handle_load_parameters *p_parameters);

/// Retains a named load target independently of the step.
///
/// @param[in] p_step Required live work condition handle.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_parameters Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_WorkCondition_get_load_parameters(const torchfea_handle_work_condition *p_step, const char *p_name,
                                                    torchfea_handle_load_parameters **p_out_parameters);

/// Reads the step name.
///
/// @param[in] p_step Live work condition handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_WorkCondition_get_name(const torchfea_handle_work_condition *p_step,
                                                                      const char **p_out_value);

/// Counts target loads.
///
/// @param[in] p_step Live work condition handle.
/// @param[out] p_out_value Required slot. Value, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_WorkCondition_get_load_count(const torchfea_handle_work_condition *p_step, size_t *p_out_value);

/// Reads a target load name.
///
/// @param[in] p_step Live work condition handle.
/// @param[in] p_index Zero-based index in map order.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_WorkCondition_get_load_name(const torchfea_handle_work_condition *p_step,
                                                                           size_t p_index, const char **p_out_value);

/// Releases an owned WorkCondition handle.
/// @param[in] p_handle Owned handle or NULL. Invalid after return.
TORCHFEA_API void torchfea_destroy_WorkCondition(torchfea_handle_work_condition *p_handle);

/// Copies Pressure inputs into a polymorphic load record.
///
/// @param[in] p_pressure Required. Scalar pressure.
/// @param[out] p_out_parameters Required slot. Release with torchfea_destroy_LoadParameters. NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_PressureParameters(const torchfea_handle_tensor *p_pressure,
                                                                torchfea_handle_load_parameters **p_out_parameters);

/// Copies ConcentrateForce inputs into a polymorphic load record.
///
/// @param[in] p_force Required. Force vector [3].
/// @param[out] p_out_parameters Required slot. Release with torchfea_destroy_LoadParameters. NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_ConcentrateForceParameters(
    const torchfea_handle_tensor *p_force, torchfea_handle_load_parameters **p_out_parameters);

/// Copies Moment inputs into a polymorphic load record.
///
/// @param[in] p_moment Required. Moment vector [3].
/// @param[out] p_out_parameters Required slot. Release with torchfea_destroy_LoadParameters. NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_MomentParameters(const torchfea_handle_tensor *p_moment,
                                                              torchfea_handle_load_parameters **p_out_parameters);

/// Copies BodyForce inputs into a polymorphic load record.
///
/// @param[in] p_force_density Required. Body force density [3].
/// @param[out] p_out_parameters Required slot. Release with torchfea_destroy_LoadParameters. NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_BodyForceParameters(const torchfea_handle_tensor *p_force_density,
                                                                 torchfea_handle_load_parameters **p_out_parameters);

/// Copies PenaltyDof inputs into a polymorphic load record.
///
/// @param[in] p_k Required. Scalar stiffness.
/// @param[in] p_target Required. Prescribed scalar coordinate.
/// @param[out] p_out_parameters Required slot. Release with torchfea_destroy_LoadParameters. NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_PenaltyDofParameters(const torchfea_handle_tensor *p_k,
                                                                  const torchfea_handle_tensor *p_target,
                                                                  torchfea_handle_load_parameters **p_out_parameters);

/// Copies SpringRpRp inputs into a polymorphic load record.
///
/// @param[in] p_k Required. Scalar stiffness.
/// @param[in] p_rest_length Optional scalar. NULL infers the initial length.
/// @param[out] p_out_parameters Required slot. Release with torchfea_destroy_LoadParameters. NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_SpringRpRpParameters(const torchfea_handle_tensor *p_k,
                                                                  const torchfea_handle_tensor *p_rest_length,
                                                                  torchfea_handle_load_parameters **p_out_parameters);

/// Copies SpringRpPoint inputs into a polymorphic load record.
///
/// @param[in] p_k Required. Scalar stiffness.
/// @param[in] p_point Required. Anchor position [3].
/// @param[in] p_rest_length Optional scalar. NULL infers the initial length.
/// @param[out] p_out_parameters Required slot. Release with torchfea_destroy_LoadParameters. NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_SpringRpPointParameters(
    const torchfea_handle_tensor *p_k, const torchfea_handle_tensor *p_point,
    const torchfea_handle_tensor *p_rest_length, torchfea_handle_load_parameters **p_out_parameters);

/// Copies SphericalJoint inputs into a polymorphic load record.
///
/// @param[in] p_k Required. Scalar stiffness.
/// @param[in] p_connection_point Required. Joint position [3].
/// @param[out] p_out_parameters Required slot. Release with torchfea_destroy_LoadParameters. NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_SphericalJointParameters(
    const torchfea_handle_tensor *p_k, const torchfea_handle_tensor *p_connection_point,
    torchfea_handle_load_parameters **p_out_parameters);

/// Copies SingleDoFJoint inputs into a polymorphic load record.
///
/// @param[in] p_k Required. Scalar stiffness.
/// @param[in] p_connection_point Required. Joint position [3].
/// @param[in] p_free_direction Required. Translation and rotation direction [6].
/// @param[out] p_out_parameters Required slot. Release with torchfea_destroy_LoadParameters. NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_SingleDoFJointParameters(
    const torchfea_handle_tensor *p_k, const torchfea_handle_tensor *p_connection_point,
    const torchfea_handle_tensor *p_free_direction, torchfea_handle_load_parameters **p_out_parameters);

/// Copies Contact inputs into a polymorphic load record.
///
/// @param[in] p_penalty_distance_f Required. Scalar penalty distance f.
/// @param[in] p_penalty_factor_f Required. Scalar penalty factor f.
/// @param[in] p_penalty_start_g Required. Scalar penalty start g.
/// @param[in] p_penalty_end_g Required. Scalar penalty end g.
/// @param[in] p_penalty_threshold_h Required. Scalar penalty threshold h.
/// @param[in] p_penalty_ratio_h Required. Scalar penalty ratio h.
/// @param[out] p_out_parameters Required slot. Release with torchfea_destroy_LoadParameters. NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_ContactParameters(const torchfea_handle_tensor *p_penalty_distance_f,
                                                               const torchfea_handle_tensor *p_penalty_factor_f,
                                                               const torchfea_handle_tensor *p_penalty_start_g,
                                                               const torchfea_handle_tensor *p_penalty_end_g,
                                                               const torchfea_handle_tensor *p_penalty_threshold_h,
                                                               const torchfea_handle_tensor *p_penalty_ratio_h,
                                                               torchfea_handle_load_parameters **p_out_parameters);

/// Copies ContactSelf inputs into a polymorphic load record.
///
/// @param[in] p_penalty_distance_f Required. Scalar penalty distance f.
/// @param[in] p_penalty_factor_f Required. Scalar penalty factor f.
/// @param[in] p_penalty_start_g Required. Scalar penalty start g.
/// @param[in] p_penalty_end_g Required. Scalar penalty end g.
/// @param[in] p_penalty_threshold_h Required. Scalar penalty threshold h.
/// @param[in] p_penalty_ratio_h Required. Scalar penalty ratio h.
/// @param[out] p_out_parameters Required slot. Release with torchfea_destroy_LoadParameters. NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_ContactSelfParameters(const torchfea_handle_tensor *p_penalty_distance_f,
                                                                   const torchfea_handle_tensor *p_penalty_factor_f,
                                                                   const torchfea_handle_tensor *p_penalty_start_g,
                                                                   const torchfea_handle_tensor *p_penalty_end_g,
                                                                   const torchfea_handle_tensor *p_penalty_threshold_h,
                                                                   const torchfea_handle_tensor *p_penalty_ratio_h,
                                                                   torchfea_handle_load_parameters **p_out_parameters);

/// Reads pressure from PressureParameters.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PressureParameters_get_pressure(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value);

/// Reads force from ConcentrateForceParameters.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ConcentrateForceParameters_get_force(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value);

/// Reads moment from MomentParameters.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_MomentParameters_get_moment(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value);

/// Reads force density from BodyForceParameters.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_BodyForceParameters_get_force_density(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value);

/// Reads k from PenaltyDofParameters.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PenaltyDofParameters_get_k(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value);

/// Reads target from PenaltyDofParameters.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PenaltyDofParameters_get_target(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value);

/// Reads k from SpringRpRpParameters.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SpringRpRpParameters_get_k(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value);

/// Reads rest length from SpringRpRpParameters.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Owned Tensor or NULL for an unset field, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SpringRpRpParameters_get_rest_length(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value);

/// Reads k from SpringRpPointParameters.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SpringRpPointParameters_get_k(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value);

/// Reads point from SpringRpPointParameters.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SpringRpPointParameters_get_point(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value);

/// Reads rest length from SpringRpPointParameters.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Owned Tensor or NULL for an unset field, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SpringRpPointParameters_get_rest_length(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value);

/// Reads penalty distance f from ContactBaseParameters.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ContactBaseParameters_get_penalty_distance_f(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value);

/// Reads penalty factor f from ContactBaseParameters.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ContactBaseParameters_get_penalty_factor_f(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value);

/// Reads penalty start g from ContactBaseParameters.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ContactBaseParameters_get_penalty_start_g(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value);

/// Reads penalty end g from ContactBaseParameters.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ContactBaseParameters_get_penalty_end_g(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value);

/// Reads penalty threshold h from ContactBaseParameters.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ContactBaseParameters_get_penalty_threshold_h(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value);

/// Reads penalty ratio h from ContactBaseParameters.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ContactBaseParameters_get_penalty_ratio_h(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value);

/// Reads k from PenaltyJointParameters.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PenaltyJointParameters_get_k(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value);

/// Reads connection point from PenaltyJointParameters.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PenaltyJointParameters_get_connection_point(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value);

/// Reads free direction from SingleDoFJointParameters.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Owned Tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SingleDoFJointParameters_get_free_direction(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value);

/// Reports the load class owning this parameter record.
///
/// @param[in] p_parameters Live load parameters handle.
/// @param[out] p_out_value Required slot. Text borrowed until the input handle expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_LoadParameters_get_type(
    const torchfea_handle_load_parameters *p_parameters, const char **p_out_value);

/// Releases an owned LoadParameters handle.
/// @param[in] p_handle Owned handle or NULL. Invalid after return.
TORCHFEA_API void torchfea_destroy_LoadParameters(torchfea_handle_load_parameters *p_handle);

/* Static solver and results */

/// Reports the backend of the last solved step in registration order.
///
/// @param[in] p_solver Solver borrowed from a live controller.
/// @param[out] p_out_name Borrowed until the next backend query on this thread, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticImplicitSolver_get_linear_solver_backend(
    const torchfea_handle_static_implicit_solver *p_solver, const char **p_out_name);

/// Reads the solver settings, including worker device names.
///
/// @param[in] p_solver Live static implicit solver handle.
/// @param[out] p_out_value Required slot. Options with device names valid until the next options query on this thread. Zeroed on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticImplicitSolver_get_options(
    const torchfea_handle_static_implicit_solver *p_solver, torchfea_static_options *p_out_value);

/// Registers an independent step in the solve tree.
///
/// @param[in] p_solver Solver borrowed from a live controller.
/// @param[in] p_step Required step. Caller retains the handle.
/// @param[in] p_parent Earlier step name, NULL to start an independent root at the initial state.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_StaticImplicitSolver_add_step(torchfea_handle_static_implicit_solver *p_solver,
                                                const torchfea_handle_work_condition *p_step, const char *p_parent);

/// Counts registered work conditions.
///
/// @param[in] p_solver Solver borrowed from a live controller.
/// @param[out] p_out_count Required slot. Number of steps, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticImplicitSolver_get_step_count(
    torchfea_handle_static_implicit_solver *p_solver, size_t *p_out_count);

/// Reads a step name in registration order.
///
/// @param[in] p_solver Solver borrowed from a live controller.
/// @param[in] p_index Zero-based step index.
/// @param[out] p_out_name Required slot. Borrowed until add_step or solver destruction, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticImplicitSolver_get_step_name(
    torchfea_handle_static_implicit_solver *p_solver, size_t p_index, const char **p_out_name);

/// Retains an accepted, partial or skipped state independently of the controller.
///
/// @param[in] p_solver Solver borrowed from a live controller.
/// @param[in] p_name Required nonempty registered name.
/// @param[out] p_out_result Required slot. Owned StaticResult on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticImplicitSolver_get_result(
    torchfea_handle_static_implicit_solver *p_solver, const char *p_name, torchfea_handle_static_result **p_out_result);

/// Copies the named target independently of solve status.
///
/// @param[in] p_solver Required live static implicit solver handle.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_step Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_StaticImplicitSolver_get_step(const torchfea_handle_static_implicit_solver *p_solver,
                                                const char *p_name, torchfea_handle_work_condition **p_out_step);

/// Reads the parent in the step tree.
///
/// @param[in] p_solver Required live static implicit solver handle.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_parent Required slot. Name borrowed until solver mutation, NULL for a root or on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticImplicitSolver_get_parent(
    const torchfea_handle_static_implicit_solver *p_solver, const char *p_name, const char **p_out_parent);

/// Restores a result independently of a model.
///
/// @param[in] p_path Required UTF-8 file path.
/// @param[out] p_out_result Required slot. Owned StaticResult on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticResult_load(const char *p_path,
                                                                 torchfea_handle_static_result **p_out_result);

/// Writes a single accepted state and its target inputs.
///
/// @param[in] p_result Required StaticResult handle.
/// @param[in] p_path Required UTF-8 file path.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticResult_save(const torchfea_handle_static_result *p_result,
                                                                 const char *p_path);

/// Reads convergence, load progress and execution metadata.
///
/// @param[in] p_result Required StaticResult handle.
/// @param[out] p_out_info Required destination. Zeroed on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticResult_get_info(const torchfea_handle_static_result *p_result,
                                                                     torchfea_result_info *p_out_info);

/// Retrieves the model identity recorded for this result.
/// @param[in] p_result Source result.
/// @param[out] p_out_hash Borrowed string for the lifetime of this result.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_StaticResult_get_model_hash(const torchfea_handle_static_result *p_result, const char **p_out_hash);

/// Provides the actual loads corresponding to the accepted displacement.
/// @param[in] p_result Executed result with accepted coordinates.
/// @param[out] p_out_step Owned work condition. Release with torchfea_destroy_WorkCondition.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticResult_get_accepted_condition(
    const torchfea_handle_static_result *p_result, torchfea_handle_work_condition **p_out_step);

/// Copies the step's target loads for replay on a compatible component.
///
/// @param[in] p_result Required StaticResult handle.
/// @param[out] p_out_step Required slot. Owned WorkCondition on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticResult_get_work_condition(
    const torchfea_handle_static_result *p_result, torchfea_handle_work_condition **p_out_step);

/// Copies the solved GC vector. Skipped steps have no vector.
///
/// @param[in] p_result Required StaticResult handle.
/// @param[out] p_out_tensor Required slot. Owned Tensor on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticResult_get_gc(const torchfea_handle_static_result *p_result,
                                                                   torchfea_handle_tensor **p_out_tensor);

/// Releases an owned StaticResult handle.
/// @param[in] p_handle Owned handle or NULL. Invalid after return.
TORCHFEA_API void torchfea_destroy_StaticResult(torchfea_handle_static_result *p_handle);

/* Working components */

/// Counts local faces of a solid element.
/// @param[in] p_element Live Element3D handle.
/// @param[out] p_out_count Number of local faces.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_surface_count(const torchfea_handle_element_3d *p_element,
                                                                           size_t *p_out_count);

/// Copies the ordered local node indices for one face.
/// @param[in] p_element Live Element3D handle.
/// @param[in] p_index Zero-based local face number.
/// @param[out] p_out_tensor Owned int64 CPU vector in face winding order.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_surface_nodes(const torchfea_handle_element_3d *p_element,
                                                                           size_t p_index,
                                                                           torchfea_handle_tensor **p_out_tensor);

/// Part-local RGC indices [element,node,3] in connectivity order.
/// @param[in] p_element Live Element3D view.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_local_rgc_indices(
    const torchfea_handle_element_3d *p_element, torchfea_handle_tensor **p_out_value);

/// Current reference integration points [element,q,3] before component construction.
/// @param[in] p_element Live Element3D view.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_gaussian_points(
    const torchfea_handle_element_3d *p_element, torchfea_handle_tensor **p_out_value);

/// Retains the active solid topology after order elevation.
///
/// @param[in] p_element Live element 3d handle.
/// @param[out] p_out_value Required slot. Value, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_definition(
    const torchfea_handle_element_3d *p_element, torchfea_handle_element_definition **p_out_value);

/// Looks up a part in the bound model.
///
/// @param[in] p_assembly Live assembly borrowed from the controller.
/// @param[in] p_name Required nonempty registered name.
/// @param[out] p_out_part Required slot. Borrowed for the assembly lifetime, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_part(torchfea_handle_assembly *p_assembly,
                                                                 const char *p_name, torchfea_handle_part **p_out_part);

/// Borrows a read-only part from a Assembly view.
/// @param[in] p_assembly Live parent, including a read-only objective view.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_part Borrowed until the parent view expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_const_part(const torchfea_handle_assembly *p_assembly,
                                                                       const char *p_name,
                                                                       const torchfea_handle_part **p_out_part);

/// Counts independent coordinates.
///
/// @param[in] p_assembly Initialized CPU assembly.
/// @param[out] p_out_count Required slot. Coordinate count, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_num_gc_dofs(const torchfea_handle_assembly *p_assembly,
                                                                        uint64_t *p_out_count);

/// Counts full coordinates.
///
/// @param[in] p_assembly Initialized CPU assembly.
/// @param[out] p_out_count Required slot. Coordinate count, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_num_rgc_dofs(const torchfea_handle_assembly *p_assembly,
                                                                         uint64_t *p_out_count);

/// Locates the load block in full coordinates.
/// @param[in] p_assembly Initialized CPU assembly.
/// @param[in] p_name Required nonempty registered name.
/// @param[out] p_out_start Required slot. First index, zero on failure.
/// @param[out] p_out_end Required slot. Exclusive end, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_load_rgc_slice(const torchfea_handle_assembly *p_assembly,
                                                                           const char *p_name, int64_t *p_out_start,
                                                                           int64_t *p_out_end);

/// Locates the constraint block in full coordinates.
/// @param[in] p_assembly Initialized CPU assembly.
/// @param[in] p_name Required nonempty registered name.
/// @param[out] p_out_start Required slot. First index, zero on failure.
/// @param[out] p_out_end Required slot. Exclusive end, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_constraint_rgc_slice(
    const torchfea_handle_assembly *p_assembly, const char *p_name, int64_t *p_out_start, int64_t *p_out_end);

/// Locates the boundary block in full coordinates.
/// @param[in] p_assembly Initialized CPU assembly.
/// @param[in] p_name Required nonempty registered name.
/// @param[out] p_out_start Required slot. First index, zero on failure.
/// @param[out] p_out_end Required slot. Exclusive end, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_boundary_rgc_slice(
    const torchfea_handle_assembly *p_assembly, const char *p_name, int64_t *p_out_start, int64_t *p_out_end);

/// Locates an instance or reference point in full coordinates.
///
/// @param[in] p_assembly Initialized CPU assembly.
/// @param[in] p_name Required nonempty registered name.
/// @param[out] p_out_start Required slot. First index, zero on failure.
/// @param[out] p_out_end Required slot. Exclusive end, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_rgc_slice(const torchfea_handle_assembly *p_assembly,
                                                                      const char *p_name, int64_t *p_out_start,
                                                                      int64_t *p_out_end);

/// Returns the driving RGC indices for a named constraint.
/// @param[in] p_assembly Live Assembly view.
/// @param[in] p_name Registered constraint name.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_constraint_input_dofs(
    const torchfea_handle_assembly *p_assembly, const char *p_name, torchfea_handle_tensor **p_out_value);

/// Returns the dependent RGC indices for a named constraint.
/// @param[in] p_assembly Live Assembly view.
/// @param[in] p_name Registered constraint name.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_constraint_output_dofs(
    const torchfea_handle_assembly *p_assembly, const char *p_name, torchfea_handle_tensor **p_out_value);

/// Returns the prescribed RGC indices for a named boundary.
/// @param[in] p_assembly Live Assembly view.
/// @param[in] p_name Registered boundary name.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_boundary_output_dofs(
    const torchfea_handle_assembly *p_assembly, const char *p_name, torchfea_handle_tensor **p_out_value);

/// Independent GC-to-RGC index vector.
/// @param[in] p_assembly Live Assembly view.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_free_rgc_indices(const torchfea_handle_assembly *p_assembly,
                                                                             torchfea_handle_tensor **p_out_value);

/// Creates a zero vector of independent coordinates.
///
/// @param[in] p_assembly Initialized CPU assembly.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_initial_gc(const torchfea_handle_assembly *p_assembly,
                                                                       torchfea_handle_tensor **p_out_tensor);

/// Reconstructs CPU displacements from the model and its current geometry.
///
/// @param[in] p_assembly Initialized CPU assembly.
/// @param[in] p_gc Required reduced displacement vector.
/// @param[out] p_out_tensor Required slot. Owned Tensor on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_gc_to_rgc(const torchfea_handle_assembly *p_assembly,
                                                                  const torchfea_handle_tensor *p_gc,
                                                                  torchfea_handle_tensor **p_out_tensor);

/// Assembly RGC indices [element,node,3] for this instance.
/// @param[in] p_instance Required live instance handle.
/// @param[in] p_name Element block name in the source part.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Instance_get_element_rgc_indices(
    const torchfea_handle_instance *p_instance, const char *p_name, torchfea_handle_tensor **p_out_tensor);

/// Direct GC indices [element,node,3], with -1 for eliminated coordinates.
/// @param[in] p_instance Required live instance handle.
/// @param[in] p_name Element block name in the source part.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Instance_get_element_gc_indices(
    const torchfea_handle_instance *p_instance, const char *p_name, torchfea_handle_tensor **p_out_tensor);

/// Returns placed coordinates [node,3] including midside nodes.
///
/// @param[in] p_instance Required live instance handle.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Instance_get_nodes(const torchfea_handle_instance *p_instance,
                                                                  torchfea_handle_tensor **p_out_tensor);

/// Prepares CPU calculation data in place after parameter changes. Component views remain valid.
///
/// @param[in] p_assembly Live assembly borrowed from the controller.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_prepare(torchfea_handle_assembly *p_assembly);

/// Borrows a named load from its owning assembly.
///
/// @param[in] p_assembly Live owner.
/// @param[in] p_name Required component name.
/// @param[out] p_out_view Borrowed until the owner is rebuilt or destroyed, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_load(torchfea_handle_assembly *p_assembly,
                                                                 const char *p_name, torchfea_handle_load **p_out_view);

/// Borrows a read-only load from a Assembly view.
/// @param[in] p_assembly Live parent, including a read-only objective view.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_view Borrowed until the parent view expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_const_load(const torchfea_handle_assembly *p_assembly,
                                                                       const char *p_name,
                                                                       const torchfea_handle_load **p_out_view);

/// Accesses a working instance.
///
/// @param[in,out] p_assembly Required live assembly handle.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_view Required slot. Borrowed until the owner is rebuilt or destroyed, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_instance(torchfea_handle_assembly *p_assembly,
                                                                     const char *p_name,
                                                                     torchfea_handle_instance **p_out_view);

/// Borrows a read-only instance from a Assembly view.
/// @param[in] p_assembly Live parent, including a read-only objective view.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_view Borrowed until the parent view expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_const_instance(const torchfea_handle_assembly *p_assembly,
                                                                           const char *p_name,
                                                                           const torchfea_handle_instance **p_out_view);

/// Accesses a working reference point.
///
/// @param[in,out] p_assembly Required live assembly handle.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_view Required slot. Borrowed until the owner is rebuilt or destroyed, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_reference_point(
    torchfea_handle_assembly *p_assembly, const char *p_name, torchfea_handle_reference_point **p_out_view);

/// Borrows a read-only reference point from a Assembly view.
/// @param[in] p_assembly Live parent, including a read-only objective view.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_view Borrowed until the parent view expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_const_reference_point(
    const torchfea_handle_assembly *p_assembly, const char *p_name, const torchfea_handle_reference_point **p_out_view);

/// Copies the original coordinates before any order promotion.
///
/// @param[in] p_part Required Part handle.
/// @param[out] p_out_tensor Required slot. Owned Tensor on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Part_get_nodes(const torchfea_handle_part *p_part,
                                                              torchfea_handle_tensor **p_out_tensor);

/// Copies the reference coordinates including promoted midside nodes.
///
/// @param[in] p_part Required Part handle.
/// @param[out] p_out_tensor Required slot. Owned Tensor on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Part_get_reference_nodes(const torchfea_handle_part *p_part,
                                                                        torchfea_handle_tensor **p_out_tensor);

/// Updates coordinates with the input graph. The source node count is fixed for the assembly.
///
/// @param[in,out] p_part Part receiving the coordinates.
/// @param[in] p_nodes Required original node coordinates [node,3].
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Part_set_parameters(torchfea_handle_part *p_part,
                                                                   const torchfea_handle_tensor *p_nodes);

/// Removes a named block from future part builds.
/// @param[in,out] p_part Editable part definition.
/// @param[in] p_name Registered block name.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PartDefinition_delete_element(torchfea_handle_part_definition *p_part,
                                                                             const char *p_name);

/// Removes a named node set from future part builds.
/// @param[in,out] p_part Editable part definition.
/// @param[in] p_name Registered node set name.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PartDefinition_delete_node_set(torchfea_handle_part_definition *p_part,
                                                                              const char *p_name);

/// Removes a named surface from future part builds.
/// @param[in,out] p_part Editable part definition.
/// @param[in] p_name Registered surface name.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_PartDefinition_delete_surface(torchfea_handle_part_definition *p_part,
                                                                             const char *p_name);

/// Counts reference nodes including any generated midside nodes.
/// @param[in] p_part Borrowed part.
/// @param[out] p_out_count Node count, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Part_get_node_count(const torchfea_handle_part *p_part,
                                                                   int64_t *p_out_count);

/// Counts node sets on the resolved mesh.
/// @param[in] p_part Borrowed part.
/// @param[out] p_out_count Node set count, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Part_get_node_set_count(const torchfea_handle_part *p_part,
                                                                       size_t *p_out_count);

/// Reads a node set name by zero-based index.
/// @param[in] p_part Borrowed part.
/// @param[in] p_index Position in sorted name order.
/// @param[out] p_out_name Borrowed string valid for the part lifetime, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Part_get_node_set_name(const torchfea_handle_part *p_part,
                                                                      size_t p_index, const char **p_out_name);

/// Copies a resolved node set including any promoted midside nodes.
/// @param[in] p_part Borrowed part.
/// @param[in] p_name Registered node set name.
/// @param[out] p_out_tensor Owned int64 tensor of part-local indices, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Part_get_node_set(const torchfea_handle_part *p_part, const char *p_name,
                                                                 torchfea_handle_tensor **p_out_tensor);

/// Copies mixed-width face connectivity in the original surface selection order.
/// @param[in] p_part Borrowed part.
/// @param[in] p_name Registered or generated surface name.
/// @param[out] p_out_offsets Owned int64 offsets [face_count+1] starting at zero, NULL on failure.
/// @param[out] p_out_nodes Owned flat int64 node indices, NULL on failure. Face i uses [offsets[i], offsets[i+1]).
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Part_get_surface_connectivity(const torchfea_handle_part *p_part,
                                                                             const char *p_name,
                                                                             torchfea_handle_tensor **p_out_offsets,
                                                                             torchfea_handle_tensor **p_out_nodes);

/// Integrates volume shape functions and combines contributions at shared nodes.
/// @param[in] p_component Prepared solid block.
/// @param[out] p_out_nodes Owned part-local int64 node indices, NULL on failure.
/// @param[out] p_out_volumes Owned reference volume per returned node, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_nodal_volumes(
    const torchfea_handle_element_3d *p_component, torchfea_handle_tensor **p_out_nodes,
    torchfea_handle_tensor **p_out_volumes);

/// Evaluates first Piola stress across all material regions of a solid block.
/// @param[in] p_component Prepared solid block.
/// @param[in] p_F Part-local deformation gradients [element,q,3,3].
/// @param[out] p_out_value Owned stress tensor [element,q,3,3], NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_first_piola_stress_from_gradient(
    const torchfea_handle_element_3d *p_component, const torchfea_handle_tensor *p_F,
    torchfea_handle_tensor **p_out_value);

/// Evaluates stored energy per unit reference volume for a single material.
/// @param[in] p_component Prepared material.
/// @param[in] p_F Deformation gradients [material row,q,3,3].
/// @param[out] p_out_value Owned energy densities [material row,q], NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_MaterialsBase_strain_energy_density_C3(
    const torchfea_handle_materials_base *p_component, const torchfea_handle_tensor *p_F,
    torchfea_handle_tensor **p_out_value);

/// Evaluates first Piola stress and the optional consistent material tangent.
/// @param[in] p_component Prepared material.
/// @param[in] p_F Deformation gradients [material row,q,3,3].
/// @param[in] p_tangent Nonzero to evaluate the tangent.
/// @param[out] p_out_stress Owned first Piola stress [material row,q,3,3], NULL on failure.
/// @param[out] p_out_tangent Owned tangent [material row,q,3,3,3,3], NULL if disabled or on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_MaterialsBase_material_Constitutive_C3(
    const torchfea_handle_materials_base *p_component, const torchfea_handle_tensor *p_F, int32_t p_tangent,
    torchfea_handle_tensor **p_out_stress, torchfea_handle_tensor **p_out_tangent);

/// Accesses the active solid block, including order elevation.
///
/// @param[in,out] p_part Required live part handle.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_view Required slot. Borrowed until the owner is rebuilt or destroyed, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Part_get_element(torchfea_handle_part *p_part, const char *p_name,
                                                                torchfea_handle_element_3d **p_out_view);

/// Borrows a read-only element from a Part view.
/// @param[in] p_part Live parent, including a read-only objective view.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_view Borrowed until the parent view expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Part_get_const_element(const torchfea_handle_part *p_part,
                                                                      const char *p_name,
                                                                      const torchfea_handle_element_3d **p_out_view);

/// Changes the working placement while retaining its graph.
///
/// @param[in,out] p_instance Required live instance handle.
/// @param[in] p_translation Translation [3] or NULL for zero.
/// @param[in] p_rotation Rotation vector [3] in radians or NULL for zero.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Instance_set_parameters(torchfea_handle_instance *p_instance,
                                                                       const torchfea_handle_tensor *p_translation,
                                                                       const torchfea_handle_tensor *p_rotation);

/// Copies the working translation vector [3]. An unset vector is zero.
///
/// @param[in] p_instance Required live instance handle.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Instance_get_translation(const torchfea_handle_instance *p_instance,
                                                                        torchfea_handle_tensor **p_out_tensor);

/// Copies the working rotation vector [3]. An unset vector is zero.
///
/// @param[in] p_instance Required live instance handle.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Instance_get_rotation(const torchfea_handle_instance *p_instance,
                                                                     torchfea_handle_tensor **p_out_tensor);

/// Changes the working position while retaining its graph.
///
/// @param[in,out] p_point Required live reference point handle.
/// @param[in] p_node Reference coordinates [3].
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ReferencePoint_set_parameters(torchfea_handle_reference_point *p_point,
                                                                             const torchfea_handle_tensor *p_node);

/// Copies the working position [3].
///
/// @param[in] p_point Required live reference point handle.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ReferencePoint_get_node(const torchfea_handle_reference_point *p_point,
                                                                       torchfea_handle_tensor **p_out_tensor);

/// Accesses the material of the active solid block.
///
/// @param[in,out] p_element Required live element 3d handle.
/// @param[in] p_name Material name.
/// @param[out] p_out_view Required slot. Borrowed until the owner is rebuilt or destroyed, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_material(torchfea_handle_element_3d *p_element,
                                                                      const char *p_name,
                                                                      torchfea_handle_materials_base **p_out_view);

/// Borrows a read-only material from a Element3D view.
/// @param[in] p_element Live parent, including a read-only objective view.
/// @param[in] p_name Nonempty UTF-8 name.
/// @param[out] p_out_view Borrowed until the parent view expires, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_const_material(
    const torchfea_handle_element_3d *p_element, const char *p_name, const torchfea_handle_materials_base **p_out_view);

/// Sets graph-connected parameters on the matching material.
///
/// @param[in,out] p_material Required live materials base handle.
/// @param[in] p_young Young modulus.
/// @param[in] p_poisson Poisson ratio.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_LinearElastic_set_parameters(torchfea_handle_materials_base *p_material,
                                                                            const torchfea_handle_tensor *p_young,
                                                                            const torchfea_handle_tensor *p_poisson);

/// Copies all working LinearElastic parameters into independent tensor handles.
/// @param[in] p_material Required live material of the matching type.
/// @param[out] p_out_young Required distinct slot. Owned handle on success, NULL on failure.
/// @param[out] p_out_poisson Required distinct slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_LinearElastic_get_parameters(
    const torchfea_handle_materials_base *p_material, torchfea_handle_tensor **p_out_young,
    torchfea_handle_tensor **p_out_poisson);

/// Sets graph-connected parameters on the matching material.
///
/// @param[in,out] p_material Required live materials base handle.
/// @param[in] p_mu Shear modulus.
/// @param[in] p_kappa Bulk modulus.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_NeoHookean_set_parameters(torchfea_handle_materials_base *p_material,
                                                                         const torchfea_handle_tensor *p_mu,
                                                                         const torchfea_handle_tensor *p_kappa);

/// Sets graph-connected parameters on the matching material.
///
/// @param[in,out] p_material Required live materials base handle.
/// @param[in] p_mu Shear modulus.
/// @param[in] p_kappa Bulk modulus.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_NeoHookeanLnJ_set_parameters(torchfea_handle_materials_base *p_material,
                                                                            const torchfea_handle_tensor *p_mu,
                                                                            const torchfea_handle_tensor *p_kappa);

/// Sets graph-connected parameters on the matching material.
///
/// @param[in,out] p_material Required live materials base handle.
/// @param[in] p_c10 First invariant coefficient.
/// @param[in] p_c01 Second invariant coefficient.
/// @param[in] p_kappa Bulk modulus.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_MooneyRivlin_set_parameters(torchfea_handle_materials_base *p_material,
                                                                           const torchfea_handle_tensor *p_c10,
                                                                           const torchfea_handle_tensor *p_c01,
                                                                           const torchfea_handle_tensor *p_kappa);

/// Sets graph-connected parameters on the matching material.
///
/// @param[in,out] p_material Required live materials base handle.
/// @param[in] p_c1 Linear coefficient.
/// @param[in] p_c2 Quadratic coefficient.
/// @param[in] p_c3 Cubic coefficient.
/// @param[in] p_kappa Bulk modulus.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Yeoh_set_parameters(torchfea_handle_materials_base *p_material,
                                                                   const torchfea_handle_tensor *p_c1,
                                                                   const torchfea_handle_tensor *p_c2,
                                                                   const torchfea_handle_tensor *p_c3,
                                                                   const torchfea_handle_tensor *p_kappa);

/// Sets graph-connected parameters on the matching material.
///
/// @param[in,out] p_material Required live materials base handle.
/// @param[in] p_mu Shear modulus.
/// @param[in] p_Jm Limiting first invariant increment.
/// @param[in] p_kappa Bulk modulus.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Gent_set_parameters(torchfea_handle_materials_base *p_material,
                                                                   const torchfea_handle_tensor *p_mu,
                                                                   const torchfea_handle_tensor *p_Jm,
                                                                   const torchfea_handle_tensor *p_kappa);

/// Sets graph-connected parameters on the matching material.
///
/// @param[in,out] p_material Required live materials base handle.
/// @param[in] p_mu Shear modulus.
/// @param[in] p_N Number of chain segments.
/// @param[in] p_kappa Bulk modulus.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ArrudaBoyce_set_parameters(torchfea_handle_materials_base *p_material,
                                                                          const torchfea_handle_tensor *p_mu,
                                                                          const torchfea_handle_tensor *p_N,
                                                                          const torchfea_handle_tensor *p_kappa);

/// Sets graph-connected parameters on the matching material.
///
/// @param[in,out] p_material Required live materials base handle.
/// @param[in] p_mu Shear modulus.
/// @param[in] p_alpha Ogden exponents.
/// @param[in] p_kappa Bulk modulus.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Ogden_set_parameters(torchfea_handle_materials_base *p_material,
                                                                    const torchfea_handle_tensor *p_mu,
                                                                    const torchfea_handle_tensor *p_alpha,
                                                                    const torchfea_handle_tensor *p_kappa);

/// Copies all working NeoHookean parameters into independent tensor handles.
/// @param[in] p_material Required live material of the matching type.
/// @param[out] p_out_mu Required distinct slot. Owned handle on success, NULL on failure.
/// @param[out] p_out_kappa Required distinct slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_NeoHookean_get_parameters(const torchfea_handle_materials_base *p_material,
                                            torchfea_handle_tensor **p_out_mu, torchfea_handle_tensor **p_out_kappa);

/// Copies all working NeoHookeanLnJ parameters into independent tensor handles.
/// @param[in] p_material Required live material of the matching type.
/// @param[out] p_out_mu Required distinct slot. Owned handle on success, NULL on failure.
/// @param[out] p_out_kappa Required distinct slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_function_NeoHookeanLnJ_get_parameters(const torchfea_handle_materials_base *p_material,
                                               torchfea_handle_tensor **p_out_mu, torchfea_handle_tensor **p_out_kappa);

/// Copies all working MooneyRivlin parameters into independent tensor handles.
/// @param[in] p_material Required live material of the matching type.
/// @param[out] p_out_c10 Required distinct slot. Owned handle on success, NULL on failure.
/// @param[out] p_out_c01 Required distinct slot. Owned handle on success, NULL on failure.
/// @param[out] p_out_kappa Required distinct slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_MooneyRivlin_get_parameters(
    const torchfea_handle_materials_base *p_material, torchfea_handle_tensor **p_out_c10,
    torchfea_handle_tensor **p_out_c01, torchfea_handle_tensor **p_out_kappa);

/// Copies all working Yeoh parameters into independent tensor handles.
/// @param[in] p_material Required live material of the matching type.
/// @param[out] p_out_c1 Required distinct slot. Owned handle on success, NULL on failure.
/// @param[out] p_out_c2 Required distinct slot. Owned handle on success, NULL on failure.
/// @param[out] p_out_c3 Required distinct slot. Owned handle on success, NULL on failure.
/// @param[out] p_out_kappa Required distinct slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Yeoh_get_parameters(const torchfea_handle_materials_base *p_material,
                                                                   torchfea_handle_tensor **p_out_c1,
                                                                   torchfea_handle_tensor **p_out_c2,
                                                                   torchfea_handle_tensor **p_out_c3,
                                                                   torchfea_handle_tensor **p_out_kappa);

/// Copies all working Gent parameters into independent tensor handles.
/// @param[in] p_material Required live material of the matching type.
/// @param[out] p_out_mu Required distinct slot. Owned handle on success, NULL on failure.
/// @param[out] p_out_jm Required distinct slot. Owned handle on success, NULL on failure.
/// @param[out] p_out_kappa Required distinct slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Gent_get_parameters(const torchfea_handle_materials_base *p_material,
                                                                   torchfea_handle_tensor **p_out_mu,
                                                                   torchfea_handle_tensor **p_out_jm,
                                                                   torchfea_handle_tensor **p_out_kappa);

/// Copies all working ArrudaBoyce parameters into independent tensor handles.
/// @param[in] p_material Required live material of the matching type.
/// @param[out] p_out_mu Required distinct slot. Owned handle on success, NULL on failure.
/// @param[out] p_out_n Required distinct slot. Owned handle on success, NULL on failure.
/// @param[out] p_out_kappa Required distinct slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ArrudaBoyce_get_parameters(
    const torchfea_handle_materials_base *p_material, torchfea_handle_tensor **p_out_mu,
    torchfea_handle_tensor **p_out_n, torchfea_handle_tensor **p_out_kappa);

/// Copies all working Ogden parameters into independent tensor handles.
/// @param[in] p_material Required live material of the matching type.
/// @param[out] p_out_mu Required distinct slot. Owned handle on success, NULL on failure.
/// @param[out] p_out_alpha Required distinct slot. Owned handle on success, NULL on failure.
/// @param[out] p_out_kappa Required distinct slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Ogden_get_parameters(const torchfea_handle_materials_base *p_material,
                                                                    torchfea_handle_tensor **p_out_mu,
                                                                    torchfea_handle_tensor **p_out_alpha,
                                                                    torchfea_handle_tensor **p_out_kappa);

/* Assembly operations and systems */

/// Reports whether the assembly completed geometry and workspace preparation.
/// @param[in] p_assembly Live assembly borrowed from the controller or a sensitivity state.
/// @param[out] p_out_prepared One when prepared, zero before preparation or on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_is_prepared(const torchfea_handle_assembly *p_assembly,
                                                                    int32_t *p_out_prepared);

/// Returns selected placed nodes, preserving the order and repetitions of the input rows.
/// @param[in] p_instance Live instance in the initialized assembly.
/// @param[in] p_indices Flat int64 part-local node indices, including any promoted nodes.
/// @param[out] p_out_tensor Owned float64 coordinates [count,3], NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Instance_get_selected_nodes(const torchfea_handle_instance *p_instance,
                                                                           const torchfea_handle_tensor *p_indices,
                                                                           torchfea_handle_tensor **p_out_tensor);

/// Expands part-local node indices into assembly RGC indices in XYZ order.
/// @param[in] p_instance Live instance in the initialized assembly.
/// @param[in] p_indices Flat int64 part-local node indices, including any promoted nodes.
/// @param[out] p_out_tensor Owned int64 indices [3*count], NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Instance_get_node_rgc_indices(const torchfea_handle_instance *p_instance,
                                                                             const torchfea_handle_tensor *p_indices,
                                                                             torchfea_handle_tensor **p_out_tensor);

/// Rotates this instance's displacement block into its source part frame.
/// @param[in] p_instance Live instance in the initialized assembly.
/// @param[in] p_rgc Full flat float64 displacement vector for the entire assembly.
/// @param[out] p_out_tensor Owned float64 displacements [3*node] in part-local XYZ order, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Instance_get_local_displacement(
    const torchfea_handle_instance *p_instance, const torchfea_handle_tensor *p_rgc,
    torchfea_handle_tensor **p_out_tensor);

/// Locates the translation components of a reference point in the full displacement vector.
/// @param[in] p_point Live reference point in the initialized assembly.
/// @param[out] p_out_tensor Owned int64 indices [3] in XYZ order, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ReferencePoint_get_translation_indices(
    const torchfea_handle_reference_point *p_point, torchfea_handle_tensor **p_out_tensor);

/// Reports whether this load is bound to an active work condition.
/// @param[in] p_load Live load borrowed from the assembly.
/// @param[out] p_out_bound One when bound, zero otherwise or on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_BaseLoad_has_parameters(const torchfea_handle_load *p_load,
                                                                       int32_t *p_out_bound);

/// Sets the component loads before evaluating forces and energy at a given GC.
///
/// @param[in,out] p_component Live component borrowed from the assembly.
/// @param[in] p_start Parent targets, NULL for a root step.
/// @param[in] p_target Required target values for every load.
/// @param[in] p_alpha Fraction from start to target in [0, 1].
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_apply(torchfea_handle_assembly *p_component,
                                                              const torchfea_handle_work_condition *p_start,
                                                              const torchfea_handle_work_condition *p_target,
                                                              double p_alpha);

/// Assembles force before elimination at the current load state.
///
/// @param[in] p_component Live component.
/// @param[in] p_gc Required reduced displacement vector.
/// @param[out] p_out_tensor Required slot. Owned Tensor on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_assemble_rgc_force(const torchfea_handle_assembly *p_component,
                                                                           const torchfea_handle_tensor *p_gc,
                                                                           torchfea_handle_tensor **p_out_tensor);

/// Assembles the reduced residual at the current load state.
///
/// @param[in] p_component Live component.
/// @param[in] p_gc Required reduced displacement vector.
/// @param[out] p_out_tensor Required slot. Owned Tensor on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_assemble_gc_force(const torchfea_handle_assembly *p_component,
                                                                          const torchfea_handle_tensor *p_gc,
                                                                          torchfea_handle_tensor **p_out_tensor);

/// Evaluates the total potential energy at the current load state.
///
/// @param[in] p_component Live component.
/// @param[in] p_gc Required reduced displacement vector.
/// @param[out] p_out_tensor Required slot. Owned Tensor on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_total_potential_energy(
    const torchfea_handle_assembly *p_component, const torchfea_handle_tensor *p_gc,
    torchfea_handle_tensor **p_out_tensor);

/// Copies the latest full coordinate workspace.
///
/// @param[in] p_component Required live assembly component handle.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_rgc(const torchfea_handle_assembly *p_component,
                                                                torchfea_handle_tensor **p_out_tensor);

/// Assembles the reduced residual and COO tangent at the current load state.
///
/// @param[in] p_component Required live assembly component handle.
/// @param[in] p_gc Reduced coordinates [num_gc_dofs].
/// @param[out] p_out_system Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_assemble_gc_system(const torchfea_handle_assembly *p_component,
                                                                           const torchfea_handle_tensor *p_gc,
                                                                           torchfea_handle_system **p_out_system);

/// Assembles the full residual and COO tangent at the current load state.
///
/// @param[in] p_component Required live assembly component handle.
/// @param[in] p_gc Reduced coordinates [num_gc_dofs].
/// @param[out] p_out_system Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_assemble_rgc_system(const torchfea_handle_assembly *p_component,
                                                                            const torchfea_handle_tensor *p_gc,
                                                                            torchfea_handle_system **p_out_system);

/// Returns placement rotation [3,3].
///
/// @param[in] p_component Required live instance component handle.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Instance_get_rotation_matrix(const torchfea_handle_instance *p_component,
                                                                            torchfea_handle_tensor **p_out_tensor);

/// Returns active flattened load values with their graph.
///
/// @param[in] p_component Required live base load component handle.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_BaseLoad_get_parameter_values(const torchfea_handle_load *p_component,
                                                                             torchfea_handle_tensor **p_out_tensor);

/// Evaluates potential energy in full assembly coordinates.
///
/// @param[in] p_component Borrowed Instance in a prepared assembly.
/// @param[in] p_rgc Full assembly float64 displacements [num_rgc].
/// @param[out] p_out_energy Owned scalar energy, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Instance_get_potential_energy(
    const torchfea_handle_instance *p_component, const torchfea_handle_tensor *p_rgc,
    torchfea_handle_tensor **p_out_energy);

/// Evaluates force contributions in full assembly coordinates.
///
/// @param[in] p_component Borrowed Instance in a prepared assembly.
/// @param[in] p_rgc Full assembly float64 displacements [num_rgc].
/// @param[out] p_out_force_indices Owned force indices [n], NULL on failure.
/// @param[out] p_out_force_values Owned force entries [n], NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Instance_get_force(const torchfea_handle_instance *p_component,
                                                                  const torchfea_handle_tensor *p_rgc,
                                                                  torchfea_handle_tensor **p_out_force_indices,
                                                                  torchfea_handle_tensor **p_out_force_values);

/// Evaluates force and tangent contributions in full assembly coordinates.
///
/// @param[in] p_component Borrowed Instance in a prepared assembly.
/// @param[in] p_rgc Full assembly float64 displacements [num_rgc].
/// @param[out] p_out_force_indices Owned force indices [n], NULL on failure.
/// @param[out] p_out_force_values Owned force entries [n], NULL on failure.
/// @param[out] p_out_indices Owned COO tangent indices [2,nnz], NULL on failure.
/// @param[out] p_out_values Owned tangent entries [nnz], NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Instance_get_force_and_tangent(
    const torchfea_handle_instance *p_component, const torchfea_handle_tensor *p_rgc,
    torchfea_handle_tensor **p_out_force_indices, torchfea_handle_tensor **p_out_force_values,
    torchfea_handle_tensor **p_out_indices, torchfea_handle_tensor **p_out_values);

/// Evaluates potential energy in full assembly coordinates.
///
/// @param[in] p_component Borrowed BaseLoad in a prepared assembly. Apply the work condition first.
/// @param[in] p_rgc Full assembly float64 displacements [num_rgc].
/// @param[out] p_out_energy Owned scalar energy, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_BaseLoad_get_potential_energy(const torchfea_handle_load *p_component,
                                                                             const torchfea_handle_tensor *p_rgc,
                                                                             torchfea_handle_tensor **p_out_energy);

/// Evaluates force contributions in full assembly coordinates.
///
/// @param[in] p_component Borrowed BaseLoad in a prepared assembly. Apply the work condition first.
/// @param[in] p_rgc Full assembly float64 displacements [num_rgc].
/// @param[out] p_out_force_indices Owned force indices [n], NULL on failure.
/// @param[out] p_out_force_values Owned force entries [n], NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_BaseLoad_get_force(const torchfea_handle_load *p_component,
                                                                  const torchfea_handle_tensor *p_rgc,
                                                                  torchfea_handle_tensor **p_out_force_indices,
                                                                  torchfea_handle_tensor **p_out_force_values);

/// Evaluates force and tangent contributions in full assembly coordinates.
///
/// @param[in] p_component Borrowed BaseLoad in a prepared assembly. Apply the work condition first.
/// @param[in] p_rgc Full assembly float64 displacements [num_rgc].
/// @param[out] p_out_force_indices Owned force indices [n], NULL on failure.
/// @param[out] p_out_force_values Owned force entries [n], NULL on failure.
/// @param[out] p_out_indices Owned COO tangent indices [2,nnz], NULL on failure.
/// @param[out] p_out_values Owned tangent entries [nnz], NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_BaseLoad_get_force_and_tangent(
    const torchfea_handle_load *p_component, const torchfea_handle_tensor *p_rgc,
    torchfea_handle_tensor **p_out_force_indices, torchfea_handle_tensor **p_out_force_values,
    torchfea_handle_tensor **p_out_indices, torchfea_handle_tensor **p_out_values);

/// Evaluates potential energy in part-local coordinates.
///
/// @param[in] p_component Borrowed Element3D in a prepared assembly.
/// @param[in] p_displacement Part-local float64 displacements [3*nodes] or [nodes,3].
/// @param[out] p_out_energy Owned scalar energy, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_potential_energy(
    const torchfea_handle_element_3d *p_component, const torchfea_handle_tensor *p_displacement,
    torchfea_handle_tensor **p_out_energy);

/// Evaluates force contributions in part-local coordinates.
///
/// @param[in] p_component Borrowed Element3D in a prepared assembly.
/// @param[in] p_displacement Part-local float64 displacements [3*nodes] or [nodes,3].
/// @param[out] p_out_force_indices Owned force indices [n], NULL on failure.
/// @param[out] p_out_force_values Owned force entries [n], NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_force(const torchfea_handle_element_3d *p_component,
                                                                   const torchfea_handle_tensor *p_displacement,
                                                                   torchfea_handle_tensor **p_out_force_indices,
                                                                   torchfea_handle_tensor **p_out_force_values);

/// Evaluates force and tangent contributions in part-local coordinates.
///
/// @param[in] p_component Borrowed Element3D in a prepared assembly.
/// @param[in] p_displacement Part-local float64 displacements [3*nodes] or [nodes,3].
/// @param[out] p_out_force_indices Owned force indices [n], NULL on failure.
/// @param[out] p_out_force_values Owned force entries [n], NULL on failure.
/// @param[out] p_out_indices Owned COO tangent indices [2,nnz], NULL on failure.
/// @param[out] p_out_values Owned tangent entries [nnz], NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_force_and_tangent(
    const torchfea_handle_element_3d *p_component, const torchfea_handle_tensor *p_displacement,
    torchfea_handle_tensor **p_out_force_indices, torchfea_handle_tensor **p_out_force_values,
    torchfea_handle_tensor **p_out_indices, torchfea_handle_tensor **p_out_values);

/// Retains the residual [dof].
///
/// @param[in] p_system Required live system handle.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_System_get_force(const torchfea_handle_system *p_system,
                                                                torchfea_handle_tensor **p_out_tensor);

/// Retains the zero-based int64 COO coordinates [2,nnz].
///
/// @param[in] p_system Required live system handle.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_System_get_indices(const torchfea_handle_system *p_system,
                                                                  torchfea_handle_tensor **p_out_tensor);

/// Retains the tangent coefficients [nnz].
///
/// @param[in] p_system Required live system handle.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_System_get_values(const torchfea_handle_system *p_system,
                                                                 torchfea_handle_tensor **p_out_tensor);

/// Releases an owned System handle.
///
/// @param[in] p_handle Owned handle or NULL. Invalid after return.
TORCHFEA_API void torchfea_destroy_System(torchfea_handle_system *p_handle);

/// Reads prepared jacobian.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_jacobian(const torchfea_handle_element_3d *p_component,
                                                                      torchfea_handle_tensor **p_out_value);

/// Reads prepared gradients.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_gradients(const torchfea_handle_element_3d *p_component,
                                                                       torchfea_handle_tensor **p_out_value);

/// Reads prepared weights.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_weights(const torchfea_handle_element_3d *p_component,
                                                                     torchfea_handle_tensor **p_out_value);

/// Interpolation values [q,node].
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_shape_functions(
    const torchfea_handle_element_3d *p_component, torchfea_handle_tensor **p_out_value);

/// Physical second derivatives of the shape functions [element,q,node,3,3].
/// @param[in] p_component Borrowed solid component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_shape_hessians(
    const torchfea_handle_element_3d *p_component, torchfea_handle_tensor **p_out_value);

/// Deformation gradients [element,q,3,3].
/// @param[in] p_component Borrowed component.
/// @param[in] p_displacement Part-local float64 displacements [node,3] or [3*node].
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_deformation_gradient(
    const torchfea_handle_element_3d *p_component, const torchfea_handle_tensor *p_displacement,
    torchfea_handle_tensor **p_out_value);

/// Energy per reference volume [element,q].
/// @param[in] p_component Borrowed component.
/// @param[in] p_displacement Part-local float64 displacements [node,3] or [3*node].
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_strain_energy_density(
    const torchfea_handle_element_3d *p_component, const torchfea_handle_tensor *p_displacement,
    torchfea_handle_tensor **p_out_value);

/// First Piola stress [element,q,3,3].
/// @param[in] p_component Borrowed component.
/// @param[in] p_displacement Part-local float64 displacements [node,3] or [3*node].
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_first_piola_stress(
    const torchfea_handle_element_3d *p_component, const torchfea_handle_tensor *p_displacement,
    torchfea_handle_tensor **p_out_value);

/// Reads prepared num nodes per element.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Count, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_num_nodes_per_element(
    const torchfea_handle_element_3d *p_component, int64_t *p_out_value);

/// Reads prepared num elements.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Count, zero on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Element3D_get_num_elements(const torchfea_handle_element_3d *p_component,
                                                                          int64_t *p_out_value);

/// Copies the prepared young parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_LinearElastic_get_young(
    const torchfea_handle_materials_base *p_component, torchfea_handle_tensor **p_out_value);

/// Copies the prepared poisson parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_LinearElastic_get_poisson(
    const torchfea_handle_materials_base *p_component, torchfea_handle_tensor **p_out_value);

/// Copies the prepared mu parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_NeoHookean_get_mu(const torchfea_handle_materials_base *p_component,
                                                                 torchfea_handle_tensor **p_out_value);

/// Copies the prepared kappa parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_NeoHookean_get_kappa(const torchfea_handle_materials_base *p_component,
                                                                    torchfea_handle_tensor **p_out_value);

/// Copies the prepared mu parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_NeoHookeanLnJ_get_mu(const torchfea_handle_materials_base *p_component,
                                                                    torchfea_handle_tensor **p_out_value);

/// Copies the prepared kappa parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_NeoHookeanLnJ_get_kappa(
    const torchfea_handle_materials_base *p_component, torchfea_handle_tensor **p_out_value);

/// Copies the prepared c10 parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_MooneyRivlin_get_c10(const torchfea_handle_materials_base *p_component,
                                                                    torchfea_handle_tensor **p_out_value);

/// Copies the prepared c01 parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_MooneyRivlin_get_c01(const torchfea_handle_materials_base *p_component,
                                                                    torchfea_handle_tensor **p_out_value);

/// Copies the prepared kappa parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_MooneyRivlin_get_kappa(const torchfea_handle_materials_base *p_component,
                                                                      torchfea_handle_tensor **p_out_value);

/// Copies the prepared c1 parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Yeoh_get_c1(const torchfea_handle_materials_base *p_component,
                                                           torchfea_handle_tensor **p_out_value);

/// Copies the prepared c2 parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Yeoh_get_c2(const torchfea_handle_materials_base *p_component,
                                                           torchfea_handle_tensor **p_out_value);

/// Copies the prepared c3 parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Yeoh_get_c3(const torchfea_handle_materials_base *p_component,
                                                           torchfea_handle_tensor **p_out_value);

/// Copies the prepared kappa parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Yeoh_get_kappa(const torchfea_handle_materials_base *p_component,
                                                              torchfea_handle_tensor **p_out_value);

/// Copies the prepared mu parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Gent_get_mu(const torchfea_handle_materials_base *p_component,
                                                           torchfea_handle_tensor **p_out_value);

/// Copies the prepared Jm parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Gent_get_jm(const torchfea_handle_materials_base *p_component,
                                                           torchfea_handle_tensor **p_out_value);

/// Copies the prepared kappa parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Gent_get_kappa(const torchfea_handle_materials_base *p_component,
                                                              torchfea_handle_tensor **p_out_value);

/// Copies the prepared mu parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ArrudaBoyce_get_mu(const torchfea_handle_materials_base *p_component,
                                                                  torchfea_handle_tensor **p_out_value);

/// Copies the prepared N parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ArrudaBoyce_get_n(const torchfea_handle_materials_base *p_component,
                                                                 torchfea_handle_tensor **p_out_value);

/// Copies the prepared kappa parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_ArrudaBoyce_get_kappa(const torchfea_handle_materials_base *p_component,
                                                                     torchfea_handle_tensor **p_out_value);

/// Copies the prepared mu parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Ogden_get_mu(const torchfea_handle_materials_base *p_component,
                                                            torchfea_handle_tensor **p_out_value);

/// Copies the prepared alpha parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Ogden_get_alpha(const torchfea_handle_materials_base *p_component,
                                                               torchfea_handle_tensor **p_out_value);

/// Copies the prepared kappa parameter.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Owned tensor, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Ogden_get_kappa(const torchfea_handle_materials_base *p_component,
                                                               torchfea_handle_tensor **p_out_value);

/// Reads the actual worker device.
///
/// @param[in] p_component Borrowed component.
/// @param[out] p_out_value Device name valid until the next device query on this thread, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Assembly_get_device(const torchfea_handle_assembly *p_component,
                                                                   const char **p_out_value);

/* Sparse linear systems */

/// Creates a sparse solver for a square matrix.
///
/// @param[in] p_matrix Sparse matrix accepted by the native solver.
/// @param[in] p_backend Native backend name or NULL for automatic selection.
/// @param[out] p_out_solver Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_create_SparseSolver(const torchfea_handle_tensor *p_matrix, const char *p_backend,
                                                          torchfea_handle_sparse_solver **p_out_solver);

/// Reports the native MKL discovery result.
///
/// @param[out] p_out_message Required slot. Borrowed for the library lifetime, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SparseSolver_pardiso_diagnostic(const char **p_out_message);

/// Constructs a sparse solver from a square COO matrix.
///
/// @param[in] p_indices Int64 row and column indices [2,nnz].
/// @param[in] p_values Floating coefficients [nnz].
/// @param[in] p_size Matrix dimension.
/// @param[in] p_backend Native backend name or NULL for automatic selection.
/// @param[out] p_out_solver Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SparseSolver_from_coo(const torchfea_handle_tensor *p_indices,
                                                                     const torchfea_handle_tensor *p_values,
                                                                     int64_t p_size, const char *p_backend,
                                                                     torchfea_handle_sparse_solver **p_out_solver);

/// Reports the selected linear backend.
///
/// @param[in,out] p_solver Required live sparse solver handle.
/// @param[out] p_out_backend Required slot. Borrowed until the next query or destruction, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SparseSolver_get_backend(torchfea_handle_sparse_solver *p_solver,
                                                                        const char **p_out_backend);

/// Prepares the matrix factors for repeated solves.
///
/// @param[in,out] p_solver Required live sparse solver handle.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SparseSolver_factorize(torchfea_handle_sparse_solver *p_solver);

/// Solves for one or more right-hand sides.
///
/// @param[in,out] p_solver Required live sparse solver handle.
/// @param[in] p_rhs Right-hand side [n] or [n,k].
/// @param[in] p_x0 CG starting value or NULL.
/// @param[in] p_tolerance CG tolerance.
/// @param[in] p_max_iterations CG iteration limit.
/// @param[out] p_out_tensor Required slot. Owned handle on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_SparseSolver_solve(torchfea_handle_sparse_solver *p_solver,
                                                                  const torchfea_handle_tensor *p_rhs,
                                                                  const torchfea_handle_tensor *p_x0,
                                                                  double p_tolerance, int64_t p_max_iterations,
                                                                  torchfea_handle_tensor **p_out_tensor);

/// Releases an owned SparseSolver handle.
///
/// @param[in] p_handle Owned handle or NULL. Invalid after return.
TORCHFEA_API void torchfea_destroy_SparseSolver(torchfea_handle_sparse_solver *p_handle);

/* Sensitivity analysis */

/// Creates a standalone analyzer from a solved model definition.
/// @param[in] p_definition Model inputs shared with the analyzer.
/// @param[out] p_out_analyzer Owned analyzer. Release with torchfea_destroy_StaticSensitivityAnalyzer.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status
torchfea_create_StaticSensitivityAnalyzer(const torchfea_handle_assembly_definition *p_definition,
                                          torchfea_handle_static_sensitivity_analyzer **p_out_analyzer);

/// Adds an independent equilibrium snapshot to an analyzer.
/// @param[in,out] p_analyzer Analyzer receiving the result.
/// @param[in] p_result Solved or loaded result for the same model.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticSensitivityAnalyzer_add_result(
    torchfea_handle_static_sensitivity_analyzer *p_analyzer, const torchfea_handle_static_result *p_result);

/// Releases the analyzer and its independent results.
/// @param[in] p_handle Owned analyzer or NULL.
TORCHFEA_API void torchfea_destroy_StaticSensitivityAnalyzer(torchfea_handle_static_sensitivity_analyzer *p_handle);

/// Applies this state's loads and borrows the shared differentiable assembly.
/// Selecting another state changes the active loads on the same assembly.
///
/// @param[in] p_state State borrowed only inside the objective callback.
/// @param[out] p_out_assembly Required slot. Borrowed until callback return, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticSensitivityState_get_assembly(
    const torchfea_handle_static_sensitivity_state *p_state, const torchfea_handle_assembly **p_out_assembly);

/// Retains the differentiable reduced displacement vector.
///
/// @param[in] p_state State borrowed only inside the objective callback.
/// @param[out] p_out_tensor Required slot. Owned Tensor on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticSensitivityState_get_gc(
    const torchfea_handle_static_sensitivity_state *p_state, torchfea_handle_tensor **p_out_tensor);

/// Retains one requested load Jacobian inside an objective.
///
/// @param[in] p_state State borrowed only inside the objective callback.
/// @param[in] p_name Required nonempty registered name.
/// @param[out] p_out_tensor Required slot. Owned Tensor on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticSensitivityState_get_jacobian(
    const torchfea_handle_static_sensitivity_state *p_state, const char *p_name, torchfea_handle_tensor **p_out_tensor);

/// Computes the selected Jacobian blocks together, sharing preparation across steps.
///
/// @param[in] p_analyzer Standalone analyzer holding the selected results.
/// @param[in] p_steps Required names of converged steps.
/// @param[in] p_step_count Number of steps, at least one.
/// @param[in] p_loads Load names or NULL to include all loads.
/// @param[in] p_load_count Number of load names, zero for all loads.
/// @param[out] p_out_jacobian Owned result, NULL on failure. Release with torchfea_destroy_Jacobian.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticSensitivityAnalyzer_get_jacobians(
    const torchfea_handle_static_sensitivity_analyzer *p_analyzer, const char *const *p_steps, size_t p_step_count,
    const char *const *p_loads, size_t p_load_count, torchfea_handle_jacobian **p_out_jacobian);

/// Copies the displacement derivatives for a named load.
///
/// @param[in] p_jacobian Required result from the batch query.
/// @param[in] p_step Selected work condition.
/// @param[in] p_load Selected load.
/// @param[out] p_out_tensor Owned matrix [GC, load parameter], NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_Jacobian_get_block(const torchfea_handle_jacobian *p_jacobian,
                                                                  const char *p_step, const char *p_load,
                                                                  torchfea_handle_tensor **p_out_tensor);

/// Releases all blocks of a Jacobian result.
/// @param[in] p_handle Owned handle or NULL. Invalid after return.
TORCHFEA_API void torchfea_destroy_Jacobian(torchfea_handle_jacobian *p_handle);

/// Solves for one load Jacobian [GC,parameter] at a converged step.
///
/// @param[in] p_analyzer Standalone analyzer holding the selected results.
/// @param[in] p_step Required step name.
/// @param[in] p_load Required load name.
/// @param[out] p_out_tensor Required slot. Owned Tensor on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticSensitivityAnalyzer_get_jacobian(
    const torchfea_handle_static_sensitivity_analyzer *p_analyzer, const char *p_step, const char *p_load,
    torchfea_handle_tensor **p_out_tensor);

/// Differentiates a multi-step objective through equilibrium.
///
/// @param[in] p_analyzer Standalone analyzer holding the selected results.
/// @param[in] p_steps Required array of distinct converged step names.
/// @param[in] p_step_count Number of selected steps.
/// @param[in] p_design Required design values at equilibrium.
/// @param[in] p_apply Required synchronous design callback.
/// @param[in] p_objective Required synchronous scalar objective callback.
/// @param[in] p_context Caller data for both callbacks, possibly NULL.
/// @param[out] p_out_tensor Required slot. Owned Tensor on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticSensitivityAnalyzer_get_sensitivity(
    const torchfea_handle_static_sensitivity_analyzer *p_analyzer, const char *const *p_steps, size_t p_step_count,
    const torchfea_handle_tensor *p_design, torchfea_apply_design p_apply, torchfea_objective p_objective,
    void *p_context, torchfea_handle_tensor **p_out_tensor);

/// Differentiates a multi-step objective through equilibrium and load Jacobians.
///
/// @param[in] p_analyzer Standalone analyzer holding the selected results.
/// @param[in] p_steps Required array of distinct converged step names.
/// @param[in] p_step_count Number of selected steps.
/// @param[in] p_loads Requested load names, NULL for zero entries.
/// @param[in] p_load_count Number of load Jacobians, zero for displacement only.
/// @param[in] p_design Required design values at equilibrium.
/// @param[in] p_apply Required synchronous design callback.
/// @param[in] p_objective Required synchronous scalar objective callback.
/// @param[in] p_context Caller data for both callbacks, possibly NULL.
/// @param[out] p_out_tensor Required slot. Owned Tensor on success, NULL on failure.
/// @return TORCHFEA_OK on success, otherwise an error status.
TORCHFEA_API torchfea_status torchfea_function_StaticSensitivityAnalyzer_get_jacobian_sensitivity(
    const torchfea_handle_static_sensitivity_analyzer *p_analyzer, const char *const *p_steps, size_t p_step_count,
    const char *const *p_loads, size_t p_load_count, const torchfea_handle_tensor *p_design,
    torchfea_apply_design p_apply, torchfea_objective p_objective, void *p_context,
    torchfea_handle_tensor **p_out_tensor);

#ifdef __cplusplus
}
#endif

#endif /* TORCHFEA_H */
