#ifndef TORCHFEA_H
#define TORCHFEA_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(TORCHFEA_BUILD_SHARED)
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

    /// Status returned by every fallible C entry point; exceptions never cross the ABI.
    typedef enum torchfea_status
    {
        TORCHFEA_OK = 0,                ///< The operation succeeded.
        TORCHFEA_INVALID_ARGUMENT = 1,  ///< A required pointer, value or handle type is invalid.
        TORCHFEA_NOT_FOUND = 2,         ///< A named entry or index does not exist.
        TORCHFEA_OUT_OF_MEMORY = 3,     ///< Allocation failed.
        TORCHFEA_CALLBACK_ERROR = 4,    ///< A user callback reported failure.
        TORCHFEA_RUNTIME_ERROR = 5,     ///< A kernel operation failed.
        TORCHFEA_BUFFER_TOO_SMALL = 6,  ///< A caller-owned buffer needs more capacity.
        TORCHFEA_UNSUPPORTED = 7        ///< The requested operation is unsupported.
    } torchfea_status;

    /// Element type of a contiguous host buffer used for Tensor exchange.
    typedef enum torchfea_dtype
    {
        TORCHFEA_FLOAT64 = 0,  ///< IEEE double precision.
        TORCHFEA_FLOAT32 = 1,  ///< IEEE single precision.
        TORCHFEA_INT64 = 2,    ///< Signed 64-bit integer.
        TORCHFEA_INT32 = 3,    ///< Signed 32-bit integer.
        TORCHFEA_BOOL = 4      ///< One byte per Boolean value, zero or one.
    } torchfea_dtype;

    /// Registry used when enumerating assembly objects or editing a work condition.
    typedef enum torchfea_registry
    {
        TORCHFEA_PARTS = 0,             ///< Shared parts.
        TORCHFEA_INSTANCES = 1,         ///< Placed instances.
        TORCHFEA_REFERENCE_POINTS = 2,  ///< Six-coordinate reference points.
        TORCHFEA_LOADS = 3,             ///< External loads.
        TORCHFEA_CONSTRAINTS = 4,       ///< Kinematic constraints.
        TORCHFEA_BOUNDARIES = 5         ///< Displacement boundaries.
    } torchfea_registry;

    /// Retained opaque Serializable handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_serializable;
    /// Retained opaque CADOperation handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_cad_operation;
    /// Retained opaque PrimitiveOperation handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_primitive_operation;
    /// Retained opaque Box handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_box;
    /// Retained opaque Wedge handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_wedge;
    /// Retained opaque Cylinder handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_cylinder;
    /// Retained opaque Sphere handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_sphere;
    /// Retained opaque Cone handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_cone;
    /// Retained opaque Torus handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_torus;
    /// Retained opaque StepImport handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_step_import;
    /// Retained opaque BooleanOperation handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_boolean_operation;
    /// Retained opaque Fuse handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_fuse;
    /// Retained opaque Cut handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_cut;
    /// Retained opaque Intersect handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_intersect;
    /// Retained opaque Fragment handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_fragment;
    /// Retained opaque TransformOperation handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_transform_operation;
    /// Retained opaque Translate handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_translate;
    /// Retained opaque Rotate handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_rotate;
    /// Retained opaque Dilate handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_dilate;
    /// Retained opaque Mirror handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_mirror;
    /// Retained opaque CADSetDefinition handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_cad_set_definition;
    /// Retained opaque CADHistory handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_cad_history;
    /// Retained opaque CADModel handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_cad_model;
    /// Retained opaque FEAController handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_fea_controller;
    /// Retained opaque Assembly handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_assembly;
    /// Retained opaque BaseSolver handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_base_solver;
    /// Retained opaque StaticImplicitSolver handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_static_implicit_solver;
    /// Retained opaque WorkCondition handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_work_condition;
    /// Retained opaque BaseObj handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_base_obj;
    /// Retained opaque Part handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_part;
    /// Retained opaque Instance handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_instance;
    /// Retained opaque ReferencePoint handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_reference_point;
    /// Retained opaque BaseElement handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_base_element;
    /// Retained opaque MaterialsBase handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_materials_base;
    /// Retained opaque BaseLoad handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_base_load;
    /// Retained opaque ContinuousLoad handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_continuous_load;
    /// Retained opaque BaseConstraint handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_base_constraint;
    /// Retained opaque BaseBoundary handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_base_boundary;
    /// Retained opaque BoundaryCondition handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_boundary_condition;
    /// Retained opaque BoundaryConditionRp handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_boundary_condition_rp;
    /// Retained opaque Couple handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_couple;
    /// Retained opaque Pressure handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_pressure;
    /// Retained opaque ConcentrateForce handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_concentrate_force;
    /// Retained opaque Moment handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_moment;
    /// Retained opaque BodyForce handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_body_force;
    /// Retained opaque PenaltyDof handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_penalty_dof;
    /// Retained opaque SpringRpRp handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_spring_rp_rp;
    /// Retained opaque SpringRpPoint handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_spring_rp_point;
    /// Retained opaque PenaltyJoint handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_penalty_joint;
    /// Retained opaque SphericalJoint handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_spherical_joint;
    /// Retained opaque SingleDoFJoint handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_single_dof_joint;
    /// Retained opaque ContactBase handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_contact_base;
    /// Retained opaque Contact handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_contact;
    /// Retained opaque ContactSelf handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_contact_self;
    /// Retained opaque LinearElastic handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_linear_elastic;
    /// Retained opaque NeoHookean handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_neo_hookean;
    /// Retained opaque NeoHookeanLnJ handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_neo_hookean_lnj;
    /// Retained opaque MooneyRivlin handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_mooney_rivlin;
    /// Retained opaque Yeoh handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_yeoh;
    /// Retained opaque Gent handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_gent;
    /// Retained opaque ArrudaBoyce handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_arruda_boyce;
    /// Retained opaque Ogden handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_ogden;
    /// Retained opaque C3D4 handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_c3d4;
    /// Retained opaque C3D10 handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_c3d10;
    /// Retained opaque C3D6 handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_c3d6;
    /// Retained opaque C3D15 handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_c3d15;
    /// Retained opaque C3D8 handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_c3d8;
    /// Retained opaque C3D20 handle; registrations share native ownership.
    typedef struct torchfea_handle_model torchfea_handle_c3d20;
    /// Retained live LibTorch Tensor, including its storage aliases and autograd history.
    typedef struct torchfea_handle_tensor torchfea_handle_tensor;
    /// Retained static equilibrium result and optional sparse factors.
    typedef struct torchfea_handle_static_result torchfea_handle_static_result;
    /// Retained sparse linear solver and its reusable factorization.
    typedef struct torchfea_handle_sparse_solver torchfea_handle_sparse_solver;
    /// Retained, source-preserving INP format model.
    typedef struct torchfea_handle_fea_inp torchfea_handle_fea_inp;
    /// Retained surface interpolation block.
    typedef struct torchfea_handle_base_surface torchfea_handle_base_surface;
    /// Retained opaque T3 interpolation block.
    typedef struct torchfea_handle_base_surface torchfea_handle_t3;
    /// Retained opaque T6 interpolation block.
    typedef struct torchfea_handle_base_surface torchfea_handle_t6;
    /// Retained opaque Q4 interpolation block.
    typedef struct torchfea_handle_base_surface torchfea_handle_q4;
    /// Retained opaque Q8 interpolation block.
    typedef struct torchfea_handle_base_surface torchfea_handle_q8;

    /// Newton iteration and load continuation settings; initialize with torchfea_options_static_default().
    typedef struct torchfea_options_static
    {
        int64_t m_maximum_iteration;  ///< Newton iterations per trial increment.
        double m_tol_error;           ///< Absolute displacement and residual tolerance.
        double m_initial_increment;   ///< First trial load increment in (0, 1].
        double m_maximum_increment;   ///< Largest permitted load increment, at most one.
        double m_minimum_increment;   ///< Smallest positive load increment.
        double m_cutback_factor;      ///< Rejected increment multiplier in (0, 1).
        double m_growth_factor;       ///< Accepted increment multiplier, at least one.
        int64_t m_maximum_cutbacks;   ///< Maximum number of rejected increments.
    } torchfea_options_static;

    /// Contact search and penalty settings; initialize with a torchfea_options_contact*_default() function.
    typedef struct torchfea_options_contact
    {
        double m_penalty_distance_f;    ///< Exponential penalty amplitude.
        double m_penalty_factor_f;      ///< Exponential penalty rate.
        double m_penalty_start_g;       ///< Start of the angular transition.
        double m_penalty_end_g;         ///< End of the angular transition.
        double m_penalty_threshold_h;   ///< Distance cutoff.
        double m_penalty_ratio_h;       ///< Relative cutoff transition width.
        double m_mesh_size;             ///< Search radius margin.
        int64_t m_pair_batch_size;      ///< Maximum element pairs per derivative batch.
        double m_ignore_min_normal;     ///< Self-contact lower normal exclusion bound.
        double m_ignore_max_normal;     ///< Self-contact upper normal exclusion bound.
        double m_initial_detact_ratio;  ///< Self-contact initial exclusion ratio.
    } torchfea_options_contact;

    /// Applies a local differentiation leaf to the assembly during a sensitivity call.
    ///
    /// @param[in] p_assembly Borrowed assembly, valid only during this call; do not destroy it.
    /// @param[in] p_design_vars Borrowed local design leaf; retain it explicitly if needed.
    /// @param[in,out] p_user_data Opaque user context, never freed by the library; may be NULL.
    /// @return TORCHFEA_OK or an error status; failures abort the sensitivity call.
    typedef torchfea_status (*torchfea_apply_callback)(torchfea_handle_assembly *p_assembly,
                                                       const torchfea_handle_tensor *p_design_vars,
                                                       void *p_user_data);

    /// Computes a scalar objective from one or more equilibrium states.
    ///
    /// @param[in] p_results Borrowed result handles in caller order, valid during this call.
    /// @param[in] p_result_count Number of handles in p_results.
    /// @param[in] p_assembly Borrowed live assembly, valid only during this call.
    /// @param[in,out] p_user_data Opaque user context, never freed by the library; may be NULL.
    /// @param[out] p_out_objective Required output; transfer one owned scalar Tensor handle to
    ///     the library, which destroys it even when the callback fails. Initialize it to NULL.
    /// @return TORCHFEA_OK or an error status; failures abort the sensitivity call.
    typedef torchfea_status (*torchfea_objective_callback)(torchfea_handle_static_result *const *p_results,
                                                           size_t p_result_count,
                                                           torchfea_handle_assembly *p_assembly,
                                                           void *p_user_data,
                                                           torchfea_handle_tensor **p_out_objective);

    /* Contract for the functions below:
     * - Handles returned through p_out_* are owned. Release them with their destroy function.
     *   torchfea_destroy_serializable accepts every model subclass, as do its class-specific destroy aliases.
     * - Inputs are borrowed during the call. Model registrations and setters retain shared objects
     *   and Tensor handles, so input handles may be destroyed after a successful call.
     * - Required pointer outputs are reset to NULL/zero on failure, except documented size-query
     *   outputs. Output slots must not overlap input handles or each other.
     * - Tensor getters retain shared storage and autograd history; they do not copy/detach data.
     * - Strings and paths are NUL-terminated UTF-8; they are copied and never retained as pointers.
     * - A handle must be live, have the documented type, and come from this library instance.
     *   NULL destroy is allowed; destroying borrowed callback handles is rejected.
     * - Calls mutating the same object or shared Tensor storage require caller synchronization.
     * - Callbacks run synchronously on the calling thread and must not throw across the ABI.
     */

    /// Returns the last C API error on the calling thread.
    ///
    /// @return Borrowed UTF-8 diagnostic valid until the next C API call on this thread.
    TORCHFEA_API const char *torchfea_function_Runtime_get_last_error();

    /// Sets the process-wide floating Tensor default.
    ///
    /// @param[in] p_dtype FLOAT64 or FLOAT32; process-wide default, set before creating models.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Runtime_set_default_dtype(torchfea_dtype p_dtype);

    /// Sets the LibTorch CPU thread count.
    ///
    /// @param[in] p_thread_count Positive number of CPU intra-operation threads.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Runtime_set_num_threads(int p_thread_count);

    /// Releases an owned Serializable handle.
    ///
    /// @param[in] p_handle Owned handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_serializable(torchfea_handle_serializable *p_handle);

    /// Retains another owned reference to the same Serializable payload.
    ///
    /// @param[in] p_handle Required live or borrowed callback handle.
    /// @param[out] p_out_handle Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Serializable_retain(
        const torchfea_handle_serializable *p_handle, torchfea_handle_serializable **p_out_handle);

    /// Releases an owned Tensor handle.
    ///
    /// @param[in] p_handle Owned handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_tensor(torchfea_handle_tensor *p_handle);

    /// Retains another owned reference to the same Tensor payload.
    ///
    /// @param[in] p_handle Required live or borrowed callback handle.
    /// @param[out] p_out_handle Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_retain(const torchfea_handle_tensor *p_handle,
                                                                 torchfea_handle_tensor **p_out_handle);

    /// Releases an owned StaticResult handle.
    ///
    /// @param[in] p_handle Owned handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_static_result(torchfea_handle_static_result *p_handle);

    /// Retains another owned reference to the same StaticResult payload.
    ///
    /// @param[in] p_handle Required live or borrowed callback handle.
    /// @param[out] p_out_handle Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_StaticResult_retain(
        const torchfea_handle_static_result *p_handle, torchfea_handle_static_result **p_out_handle);

    /// Releases an owned SparseSolver handle.
    ///
    /// @param[in] p_handle Owned handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_sparse_solver(torchfea_handle_sparse_solver *p_handle);

    /// Retains another owned reference to the same SparseSolver payload.
    ///
    /// @param[in] p_handle Required live or borrowed callback handle.
    /// @param[out] p_out_handle Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_SparseSolver_retain(
        const torchfea_handle_sparse_solver *p_handle, torchfea_handle_sparse_solver **p_out_handle);

    /// Releases an owned FeaInp handle.
    ///
    /// @param[in] p_handle Owned handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_fea_inp(torchfea_handle_fea_inp *p_handle);

    /// Retains another owned reference to the same FeaInp payload.
    ///
    /// @param[in] p_handle Required live or borrowed callback handle.
    /// @param[out] p_out_handle Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_FeaInp_retain(const torchfea_handle_fea_inp *p_handle,
                                                                  torchfea_handle_fea_inp **p_out_handle);

    /// Releases an owned BaseSurface handle.
    ///
    /// @param[in] p_handle Owned handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_base_surface(torchfea_handle_base_surface *p_handle);

    /// Retains another owned reference to the same BaseSurface payload.
    ///
    /// @param[in] p_handle Required live or borrowed callback handle.
    /// @param[out] p_out_handle Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_BaseSurface_retain(
        const torchfea_handle_base_surface *p_handle, torchfea_handle_base_surface **p_out_handle);

    /// Retains a caller Tensor without detaching its graph.
    ///
    /// The C++ adapter must share LibTorch and its C++ ABI with this library. The
    /// caller may destroy its source Tensor after this call. Raw-buffer import cannot preserve
    /// an upstream automatic differentiation graph.
    ///
    /// @param[in] p_tensor Address of a live C++ torch::Tensor in the same ABI/runtime; never a data pointer.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Tensor_from_libtorch(const void *p_tensor, torchfea_handle_tensor **p_out_tensor);

    /// Copies a live Tensor handle into caller-owned C++ storage.
    ///
    /// @param[in] p_tensor Required live Tensor; storage and autograd history are retained.
    /// @param[in] p_destination Address of an already constructed C++ torch::Tensor in the same ABI/runtime.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_to_libtorch(const torchfea_handle_tensor *p_tensor,
                                                                      void *p_destination);

    /// Retains a live TensorImpl supplied by a shared-runtime PyTorch capsule.
    ///
    /// This is an opaque runtime bridge for ctypes. The pointer must come from PyTorch's
    /// tensor-implementation capsule in the same LibTorch runtime, never from data_ptr().
    /// Storage, view relationships and upstream autograd history are retained.
    ///
    /// @param[in] p_impl Borrowed live TensorImpl pointer; the source Tensor must outlive this call.
    /// @param[out] p_out_tensor Owned retained Tensor wrapper, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise an error status.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_from_tensor_impl(
        const void *p_impl, torchfea_handle_tensor **p_out_tensor);

    /// Borrows a live TensorImpl for PyTorch's tensor-implementation capsule consumer.
    ///
    /// @param[in] p_tensor Live Tensor wrapper in the same LibTorch runtime as PyTorch.
    /// @param[out] p_out_impl Borrowed pointer valid while p_tensor remains alive; do not free it.
    /// @return TORCHFEA_OK on success; otherwise an error status.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_get_tensor_impl(
        const torchfea_handle_tensor *p_tensor, void **p_out_impl);

    /// Retains a compiled native extension object.
    ///
    /// @param[in] p_object Address of std::shared_ptr<torchfea::Serializable> with the same C++ ABI/runtime.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Serializable_from_native(
        const void *p_object, torchfea_handle_serializable **p_out_object);

    /// Retains the native object for a shared-runtime C++ adapter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_destination Address of an already constructed std::shared_ptr<torchfea::Serializable>.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Serializable_to_native(
        const torchfea_handle_serializable *p_object, void *p_destination);

    /// Copies the concrete archive type name.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_buffer Caller buffer, or NULL with zero capacity to query size.
    /// @param[in] p_capacity Buffer capacity in bytes.
    /// @param[out] p_required Required capacity including NUL, also reported for small buffers.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Serializable_get_class_name(
        const torchfea_handle_serializable *p_object, char *p_buffer, size_t p_capacity, size_t *p_required);

    /// Copies a dense host buffer into a new independent Tensor.
    ///
    /// @param[in] p_data Contiguous host values, NULL only for zero elements; copied before return.
    /// @param[in] p_byte_count Exact source byte count for the requested shape and dtype.
    /// @param[in] p_shape Nonnegative dimensions; NULL when rank is zero.
    /// @param[in] p_rank Number of dimensions; zero creates a scalar.
    /// @param[in] p_dtype Host element type.
    /// @param[in] p_device Destination device such as cpu or cuda:0; NULL selects CPU.
    /// @param[in] p_requires_grad Zero or one; gradients require floating point.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_tensor(const void *p_data,
                                                        size_t p_byte_count,
                                                        const int64_t *p_shape,
                                                        size_t p_rank,
                                                        torchfea_dtype p_dtype,
                                                        const char *p_device,
                                                        int p_requires_grad,
                                                        torchfea_handle_tensor **p_out_tensor);

    /// Reports dense Tensor shape rank, scalar type and storage byte count.
    ///
    /// @param[in] p_tensor Required live Tensor; storage and autograd history are retained.
    /// @param[out] p_out_dtype Required dtype output; zero on failure.
    /// @param[out] p_out_rank Required rank output; zero on failure.
    /// @param[out] p_out_byte_count Required byte count output; zero on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_get_metadata(const torchfea_handle_tensor *p_tensor,
                                                                       torchfea_dtype *p_out_dtype,
                                                                       size_t *p_out_rank,
                                                                       size_t *p_out_byte_count);

    /// Copies the Tensor shape into caller storage.
    ///
    /// @param[in] p_tensor Required live Tensor; storage and autograd history are retained.
    /// @param[in] p_shape Destination dimension array; NULL is allowed for rank zero.
    /// @param[in] p_capacity Number of int64_t slots in p_shape.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_copy_shape(const torchfea_handle_tensor *p_tensor,
                                                                     int64_t *p_shape,
                                                                     size_t p_capacity);

    /// Copies dense contiguous values to host memory without modifying the source graph.
    ///
    /// @param[in] p_tensor Required live Tensor; storage and autograd history are retained.
    /// @param[in] p_data Host destination; may be NULL for zero bytes.
    /// @param[in] p_byte_count Destination byte capacity, at least the metadata byte_count.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_copy_data(const torchfea_handle_tensor *p_tensor,
                                                                    void *p_data,
                                                                    size_t p_byte_count);

    /// Copies the Tensor device string.
    ///
    /// @param[in] p_tensor Required live Tensor; storage and autograd history are retained.
    /// @param[out] p_buffer Caller buffer, or NULL with zero capacity to query size.
    /// @param[in] p_capacity Buffer capacity in bytes.
    /// @param[out] p_required Required capacity including NUL, also reported for small buffers.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_get_device(const torchfea_handle_tensor *p_tensor,
                                                                     char *p_buffer,
                                                                     size_t p_capacity,
                                                                     size_t *p_required);

    /// Copies Tensor storage while preserving its derivative relationship.
    ///
    /// @param[in] p_tensor Required live Tensor; storage and autograd history are retained.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_clone(const torchfea_handle_tensor *p_tensor,
                                                                torchfea_handle_tensor **p_out_tensor);

    /// Returns a graph-free Tensor sharing the input storage.
    ///
    /// @param[in] p_tensor Required live Tensor; storage and autograd history are retained.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_detach(const torchfea_handle_tensor *p_tensor,
                                                                 torchfea_handle_tensor **p_out_tensor);

    /// Sums all Tensor entries into a differentiable scalar.
    ///
    /// @param[in] p_tensor Required live Tensor; storage and autograd history are retained.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_sum(const torchfea_handle_tensor *p_tensor,
                                                              torchfea_handle_tensor **p_out_tensor);

    /// Converts Tensor dtype and device while retaining differentiable conversions.
    ///
    /// @param[in] p_tensor Required live Tensor; storage and autograd history are retained.
    /// @param[in] p_device Destination device; NULL selects CPU.
    /// @param[in] p_dtype Destination element type.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_to(const torchfea_handle_tensor *p_tensor,
                                                             const char *p_device,
                                                             torchfea_dtype p_dtype,
                                                             torchfea_handle_tensor **p_out_tensor);

    /// Changes the Tensor gradient-recording flag.
    ///
    /// @param[in] p_tensor Live Tensor wrapper, normally a floating leaf.
    /// @param[in] p_requires_grad Zero or one.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_set_requires_grad(torchfea_handle_tensor *p_tensor,
                                                                            int p_requires_grad);

    /// Computes a differentiable elementwise add with LibTorch broadcasting.
    ///
    /// @param[in] p_left Required live Tensor; storage and autograd history are retained.
    /// @param[in] p_right Required live Tensor; storage and autograd history are retained.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_add(const torchfea_handle_tensor *p_left,
                                                              const torchfea_handle_tensor *p_right,
                                                              torchfea_handle_tensor **p_out_tensor);

    /// Computes a differentiable elementwise multiply with LibTorch broadcasting.
    ///
    /// @param[in] p_left Required live Tensor; storage and autograd history are retained.
    /// @param[in] p_right Required live Tensor; storage and autograd history are retained.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_multiply(const torchfea_handle_tensor *p_left,
                                                                   const torchfea_handle_tensor *p_right,
                                                                   torchfea_handle_tensor **p_out_tensor);

    /// Computes a differentiable elementwise subtract with LibTorch broadcasting.
    ///
    /// @param[in] p_left Required live Tensor; storage and autograd history are retained.
    /// @param[in] p_right Required live Tensor; storage and autograd history are retained.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_subtract(const torchfea_handle_tensor *p_left,
                                                                   const torchfea_handle_tensor *p_right,
                                                                   torchfea_handle_tensor **p_out_tensor);

    /// Raises each Tensor entry to a scalar power.
    ///
    /// @param[in] p_tensor Required live Tensor; storage and autograd history are retained.
    /// @param[in] p_exponent Power exponent.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_pow(const torchfea_handle_tensor *p_tensor,
                                                              double p_exponent,
                                                              torchfea_handle_tensor **p_out_tensor);

    /// Reshapes a Tensor while preserving its graph and view semantics.
    ///
    /// @param[in] p_tensor Required live Tensor; storage and autograd history are retained.
    /// @param[in] p_shape Target shape, with at most one inferred -1 dimension; NULL for rank zero.
    /// @param[in] p_rank Target number of dimensions.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_reshape(const torchfea_handle_tensor *p_tensor,
                                                                  const int64_t *p_shape,
                                                                  size_t p_rank,
                                                                  torchfea_handle_tensor **p_out_tensor);

    /// Selects an index along one Tensor axis and returns a differentiable view.
    ///
    /// @param[in] p_tensor Required live Tensor; storage and autograd history are retained.
    /// @param[in] p_dimension Dimension to select, supporting negative dimensions.
    /// @param[in] p_index Zero-based index, supporting negative indices.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_select(const torchfea_handle_tensor *p_tensor,
                                                                 int64_t p_dimension,
                                                                 int64_t p_index,
                                                                 torchfea_handle_tensor **p_out_tensor);

    /// Returns a differentiable contiguous-axis slice sharing storage.
    ///
    /// @param[in] p_tensor Required live Tensor; storage and autograd history are retained.
    /// @param[in] p_dimension Axis to slice.
    /// @param[in] p_start First selected entry.
    /// @param[in] p_length Number of entries, nonnegative.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_narrow(const torchfea_handle_tensor *p_tensor,
                                                                 int64_t p_dimension,
                                                                 int64_t p_start,
                                                                 int64_t p_length,
                                                                 torchfea_handle_tensor **p_out_tensor);

    /// Concatenates Tensor handles in caller order.
    ///
    /// @param[in] p_tensors Required array of Tensor handles.
    /// @param[in] p_count Positive number of input handles.
    /// @param[in] p_dimension Concatenation axis.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_cat(const torchfea_handle_tensor *const *p_tensors,
                                                              size_t p_count,
                                                              int64_t p_dimension,
                                                              torchfea_handle_tensor **p_out_tensor);

    /// Returns a vector-Jacobian product without accumulating leaf gradients.
    ///
    /// @param[in] p_output Required live Tensor; storage and autograd history are retained.
    /// @param[in] p_input Required live Tensor; storage and autograd history are retained.
    /// @param[in] p_seed Optional VJP seed with output shape; NULL requires scalar output.
    /// @param[in] p_retain_graph Retain graph references for another derivative call.
    /// @param[in] p_create_graph Record derivative operations for higher derivatives.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Tensor_grad(const torchfea_handle_tensor *p_output,
                                                               const torchfea_handle_tensor *p_input,
                                                               const torchfea_handle_tensor *p_seed,
                                                               int p_retain_graph,
                                                               int p_create_graph,
                                                               torchfea_handle_tensor **p_out_tensor);

    /// Creates a FEAController object.
    ///
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_create_fea_controller(torchfea_handle_fea_controller **p_out_object);

    /// Releases a FEAController handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned FEAController handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_fea_controller(torchfea_handle_fea_controller *p_object);

    /// Creates a Assembly object.
    ///
    /// @param[in] p_device Assembly coordinate device; NULL selects CPU.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_assembly(const char *p_device,
                                                          torchfea_handle_assembly **p_out_object);

    /// Releases a Assembly handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned Assembly handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_assembly(torchfea_handle_assembly *p_object);

    /// Retains the assembly used by this controller.
    ///
    /// @param[in] p_controller Required live model handle of the documented class.
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_FEAController_set_assembly(
        const torchfea_handle_fea_controller *p_controller, const torchfea_handle_assembly *p_assembly);

    /// Retains the selected static solver.
    ///
    /// @param[in] p_controller Required live model handle of the documented class.
    /// @param[in] p_solver Required live model handle of the documented class.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_FEAController_set_solver(
        const torchfea_handle_fea_controller *p_controller, const torchfea_handle_base_solver *p_solver);

    /// Retains the controller assembly.
    ///
    /// @param[in] p_controller Required live model handle of the documented class.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_FEAController_get_assembly(
        const torchfea_handle_fea_controller *p_controller, torchfea_handle_assembly **p_out_object);

    /// Retains the controller solver.
    ///
    /// @param[in] p_controller Required live model handle of the documented class.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_FEAController_get_solver(
        const torchfea_handle_fea_controller *p_controller, torchfea_handle_base_solver **p_out_object);

    /// Initializes the assembly and binds it to the selected solver.
    ///
    /// @param[in] p_controller Required live model handle of the documented class.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_FEAController_initialize(const torchfea_handle_fea_controller *p_controller);

    /// Moves model tensors while preserving their graph.
    ///
    /// @param[in] p_controller Required live model handle of the documented class.
    /// @param[in] p_device Target device; NULL selects CPU.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_FEAController_change_device(
        const torchfea_handle_fea_controller *p_controller, const char *p_device);

    /// Solves static equilibrium and returns the last accepted state.
    ///
    /// TORCHFEA_OK indicates a completed call, not convergence. Check StaticResult_get_converged().
    ///
    /// @param[in] p_controller Required live model handle of the documented class.
    /// @param[in] p_gc0 Optional reduced coordinates [n_free]; NULL projects the solver's retained RGC.
    /// @param[in] p_initialize Nonzero initializes the model before solving.
    /// @param[in] p_need_jacobian Nonzero computes displacement/load Jacobians.
    /// @param[out] p_out_result Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_FEAController_solve(const torchfea_handle_fea_controller *p_controller,
                                          const torchfea_handle_tensor *p_gc0,
                                          int p_initialize,
                                          int p_need_jacobian,
                                          torchfea_handle_static_result **p_out_result);

    /// Saves a complete native model and its identity.
    ///
    /// @param[in] p_controller Required live model handle of the documented class.
    /// @param[in] p_path Required UTF-8 NPZ output path.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_FEAController_save_model(
        const torchfea_handle_fea_controller *p_controller, const char *p_path);

    /// Loads a model and rebuilds its object links and coordinate layout.
    ///
    /// @param[in] p_path Required UTF-8 NPZ input path.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_FEAController_load_model(
        const char *p_path, torchfea_handle_fea_controller **p_out_object);

    /// Copies the model identity, excluding load parameters, enabled flags and the solver.
    ///
    /// @param[in] p_controller Required live model handle of the documented class.
    /// @param[out] p_buffer Caller buffer, or NULL with zero capacity to query size.
    /// @param[in] p_capacity Buffer capacity in bytes.
    /// @param[out] p_required Required capacity including NUL, also reported for small buffers.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_FEAController_get_model_hash(const torchfea_handle_fea_controller *p_controller,
                                                   char *p_buffer,
                                                   size_t p_capacity,
                                                   size_t *p_required);

    /// Exports the undeformed static model using default increment settings.
    ///
    /// @param[in] p_controller Required live model handle of the documented class.
    /// @param[in] p_path Required UTF-8 output path.
    /// @param[in] p_native_interactions Allow ideal connector mappings for penalty joints.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_FEAController_export_inp(
        const torchfea_handle_fea_controller *p_controller, const char *p_path, int p_native_interactions);

    /// Registers a shared part.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_part Required live model handle of the documented class.
    /// @param[in] p_name Required registry name; copied before return.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Assembly_add_part(
        const torchfea_handle_assembly *p_assembly, const torchfea_handle_part *p_part, const char *p_name);

    /// Retains a registered part.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_name Required registry name.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Assembly_get_part(
        const torchfea_handle_assembly *p_assembly, const char *p_name, torchfea_handle_part **p_out_object);

    /// Removes a registered part.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_name Required registry name.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_delete_part(const torchfea_handle_assembly *p_assembly, const char *p_name);

    /// Registers a shared instance.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_instance Required live model handle of the documented class.
    /// @param[in] p_name Required registry name; copied before return.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_add_instance(const torchfea_handle_assembly *p_assembly,
                                            const torchfea_handle_instance *p_instance,
                                            const char *p_name);

    /// Retains a registered instance.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_name Required registry name.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_get_instance(const torchfea_handle_assembly *p_assembly,
                                            const char *p_name,
                                            torchfea_handle_instance **p_out_object);

    /// Removes a registered instance.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_name Required registry name.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Assembly_delete_instance(
        const torchfea_handle_assembly *p_assembly, const char *p_name);

    /// Registers a shared reference point.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_reference_point Required live model handle of the documented class.
    /// @param[in] p_name Required registry name; copied before return.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_add_reference_point(const torchfea_handle_assembly *p_assembly,
                                                   const torchfea_handle_reference_point *p_reference_point,
                                                   const char *p_name);

    /// Retains a registered reference point.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_name Required registry name.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_get_reference_point(const torchfea_handle_assembly *p_assembly,
                                                   const char *p_name,
                                                   torchfea_handle_reference_point **p_out_object);

    /// Removes a registered reference point.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_name Required registry name.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Assembly_delete_reference_point(
        const torchfea_handle_assembly *p_assembly, const char *p_name);

    /// Registers a shared load.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_load Required live model handle of the documented class.
    /// @param[in] p_name Required registry name; copied before return.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_add_load(const torchfea_handle_assembly *p_assembly,
                                        const torchfea_handle_base_load *p_load,
                                        const char *p_name);

    /// Retains a registered load.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_name Required registry name.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_get_load(const torchfea_handle_assembly *p_assembly,
                                        const char *p_name,
                                        torchfea_handle_base_load **p_out_object);

    /// Removes a registered load.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_name Required registry name.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_delete_load(const torchfea_handle_assembly *p_assembly, const char *p_name);

    /// Registers a shared constraint.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_constraint Required live model handle of the documented class.
    /// @param[in] p_name Required registry name; copied before return.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_add_constraint(const torchfea_handle_assembly *p_assembly,
                                              const torchfea_handle_base_constraint *p_constraint,
                                              const char *p_name);

    /// Retains a registered constraint.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_name Required registry name.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_get_constraint(const torchfea_handle_assembly *p_assembly,
                                              const char *p_name,
                                              torchfea_handle_base_constraint **p_out_object);

    /// Removes a registered constraint.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_name Required registry name.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Assembly_delete_constraint(
        const torchfea_handle_assembly *p_assembly, const char *p_name);

    /// Registers a shared boundary.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_boundary Required live model handle of the documented class.
    /// @param[in] p_name Required registry name; copied before return.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_add_boundary(const torchfea_handle_assembly *p_assembly,
                                            const torchfea_handle_base_boundary *p_boundary,
                                            const char *p_name);

    /// Retains a registered boundary.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_name Required registry name.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_get_boundary(const torchfea_handle_assembly *p_assembly,
                                            const char *p_name,
                                            torchfea_handle_base_boundary **p_out_object);

    /// Removes a registered boundary.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_name Required registry name.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Assembly_delete_boundary(
        const torchfea_handle_assembly *p_assembly, const char *p_name);

    /// Initializes geometry, object indices, constraints and the coordinate layout.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_initialize(const torchfea_handle_assembly *p_assembly);

    /// Rebuilds the enabled-object plans and free-coordinate layout.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_define_required_dofs(const torchfea_handle_assembly *p_assembly);

    /// Retains a solver's reduced coordinates at initialization or its last accepted equilibrium.
    ///
    /// @param[in] p_solver Initialized BaseSolver or derived solver; the assembly holds only the layout.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_BaseSolver_get_gc(
        const torchfea_handle_base_solver *p_solver, torchfea_handle_tensor **p_out_tensor);

    /// Counts the full-coordinate blocks retained by one solver.
    ///
    /// @param[in] p_solver Required BaseSolver or derived solver.
    /// @param[out] p_out_count Required output; zero before initialization or on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_BaseSolver_get_rgc_count(
        const torchfea_handle_base_solver *p_solver, size_t *p_out_count);

    /// Retains one solver-owned full-coordinate block without reconstructing or copying it.
    ///
    /// @param[in] p_solver Initialized BaseSolver or derived solver.
    /// @param[in] p_index Zero-based retained block index, smaller than BaseSolver_get_rgc_count().
    /// @param[out] p_out_tensor Required output; owned Tensor sharing storage and graph, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_BaseSolver_get_rgc(
        const torchfea_handle_base_solver *p_solver, size_t p_index, torchfea_handle_tensor **p_out_tensor);

    /// Assembles internal minus external residual on reduced coordinates.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_gc Reduced coordinates [n_free] with assembly dtype/device.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_assemble_force(const torchfea_handle_assembly *p_assembly,
                                              const torchfea_handle_tensor *p_gc,
                                              torchfea_handle_tensor **p_out_tensor);

    /// Evaluates scalar total potential energy.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_gc Reduced coordinates [n_free] with assembly dtype/device.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_total_potential_energy(const torchfea_handle_assembly *p_assembly,
                                                      const torchfea_handle_tensor *p_gc,
                                                      torchfea_handle_tensor **p_out_tensor);

    /// Assembles residual [n_free], COO indices [2, nnz] and tangent values [nnz].
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_gc Reduced coordinates [n_free].
    /// @param[out] p_out_residual Required output; owned handle on success, NULL on failure.
    /// @param[out] p_out_indices Required output; owned handle on success, NULL on failure.
    /// @param[out] p_out_values Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_assemble_stiffness_matrix(const torchfea_handle_assembly *p_assembly,
                                                         const torchfea_handle_tensor *p_gc,
                                                         torchfea_handle_tensor **p_out_residual,
                                                         torchfea_handle_tensor **p_out_indices,
                                                         torchfea_handle_tensor **p_out_values);

    /// Counts entries in one assembly registry.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_registry Registry to enumerate in lexical name order.
    /// @param[out] p_out_count Required number of entries; zero on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Assembly_get_object_count(
        const torchfea_handle_assembly *p_assembly, torchfea_registry p_registry, size_t *p_out_count);

    /// Copies a registry name at a lexical index.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_registry Registry to enumerate in lexical name order.
    /// @param[in] p_index Zero-based lexical registry index.
    /// @param[out] p_buffer Caller buffer, or NULL with zero capacity for a size query.
    /// @param[in] p_capacity Buffer capacity in bytes.
    /// @param[out] p_required Required bytes including NUL, also reported for small buffers.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_get_object_name(const torchfea_handle_assembly *p_assembly,
                                               torchfea_registry p_registry,
                                               size_t p_index,
                                               char *p_buffer,
                                               size_t p_capacity,
                                               size_t *p_required);

    /// Creates a WorkCondition object.
    ///
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_create_work_condition(torchfea_handle_work_condition **p_out_object);

    /// Releases a WorkCondition handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned WorkCondition handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_work_condition(torchfea_handle_work_condition *p_object);

    /// Captures shared load parameters and enabled flags.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Assembly_get_work_conditions(
        const torchfea_handle_assembly *p_assembly, torchfea_handle_work_condition **p_out_object);

    /// Restores load parameters and enabled flags from a WorkCondition.
    ///
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @param[in] p_condition Required live model handle of the documented class.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Assembly_set_work_conditions(
        const torchfea_handle_assembly *p_assembly, const torchfea_handle_work_condition *p_condition);

    /// Stores live load parameters in a work condition.
    ///
    /// @param[in] p_condition Required live model handle of the documented class.
    /// @param[in] p_name Load registry name.
    /// @param[in] p_parameters Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_WorkCondition_set_load_parameters(const torchfea_handle_work_condition *p_condition,
                                                        const char *p_name,
                                                        const torchfea_handle_tensor *p_parameters);

    /// Retains load parameters stored in a work condition.
    ///
    /// @param[in] p_condition Required live model handle of the documented class.
    /// @param[in] p_name Load registry name.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_WorkCondition_get_load_parameters(const torchfea_handle_work_condition *p_condition,
                                                        const char *p_name,
                                                        torchfea_handle_tensor **p_out_tensor);

    /// Updates one work-condition enabled flag.
    ///
    /// @param[in] p_condition Required live model handle of the documented class.
    /// @param[in] p_registry Instances, loads, constraints or boundaries.
    /// @param[in] p_name Registry name.
    /// @param[in] p_enabled -1 for the native unset flag, 0 for disabled, 1 for enabled.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_WorkCondition_set_enabled(const torchfea_handle_work_condition *p_condition,
                                                torchfea_registry p_registry,
                                                const char *p_name,
                                                int p_enabled);

    /// Sets a model object activation flag.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_enabled -1 unset, 0 disabled, 1 enabled; rebuild assembly DoFs after changing.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_BaseObj_set_enabled(const torchfea_handle_base_obj *p_object, int p_enabled);

    /// Creates a Part object.
    ///
    /// @param[in] p_nodes Reference coordinates [node, xyz], floating point.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_part(const torchfea_handle_tensor *p_nodes,
                                                      torchfea_handle_part **p_out_object);

    /// Releases a Part handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned Part handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_part(torchfea_handle_part *p_object);

    /// Creates a Instance object.
    ///
    /// @param[in] p_part_name Required registered part name.
    /// @param[in] p_translation Optional translation [3]; NULL is zero.
    /// @param[in] p_rotation Optional rotation vector [3] in radians; NULL is zero.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_instance(const char *p_part_name,
                                                          const torchfea_handle_tensor *p_translation,
                                                          const torchfea_handle_tensor *p_rotation,
                                                          torchfea_handle_instance **p_out_object);

    /// Releases a Instance handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned Instance handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_instance(torchfea_handle_instance *p_object);

    /// Creates a ReferencePoint object.
    ///
    /// @param[in] p_node Initial Cartesian position [3].
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_reference_point(
        const torchfea_handle_tensor *p_node, torchfea_handle_reference_point **p_out_object);

    /// Releases a ReferencePoint handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned ReferencePoint handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_reference_point(torchfea_handle_reference_point *p_object);

    /// Retains the live nodes Tensor.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Part_get_nodes(const torchfea_handle_part *p_object,
                                                                  torchfea_handle_tensor **p_out_tensor);

    /// Retains a replacement nodes Tensor without detaching its graph.
    ///
    /// Reinitialize after geometry/layout changes. Parameters must match the native object layout.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_nodes Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Part_set_nodes(const torchfea_handle_part *p_object,
                                                                  const torchfea_handle_tensor *p_nodes);

    /// Retains the live node Tensor.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ReferencePoint_get_node(
        const torchfea_handle_reference_point *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Retains a replacement node Tensor without detaching its graph.
    ///
    /// Reinitialize after geometry/layout changes. Parameters must match the native object layout.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_node Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ReferencePoint_set_node(
        const torchfea_handle_reference_point *p_object, const torchfea_handle_tensor *p_node);

    /// Retains the live parameters Tensor.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_BaseLoad_get_parameters(
        const torchfea_handle_base_load *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Retains a replacement parameters Tensor without detaching its graph.
    ///
    /// Reinitialize after geometry/layout changes. Parameters must match the native object layout.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_parameters Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_BaseLoad_set_parameters(
        const torchfea_handle_base_load *p_object, const torchfea_handle_tensor *p_parameters);

    /// Evaluates transformed reference node positions [node, xyz].
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Instance_get_nodes(
        const torchfea_handle_instance *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Registers a shared solid element block.
    ///
    /// @param[in] p_part Required live model handle of the documented class.
    /// @param[in] p_element Required live model handle of the documented class.
    /// @param[in] p_name Required element block name.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Part_add_element(const torchfea_handle_part *p_part,
                                       const torchfea_handle_base_element *p_element,
                                       const char *p_name);

    /// Retains a named element block.
    ///
    /// @param[in] p_part Required live model handle of the documented class.
    /// @param[in] p_name Element block name.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Part_get_element(
        const torchfea_handle_part *p_part, const char *p_name, torchfea_handle_base_element **p_out_object);

    /// Adds or replaces a named node set.
    ///
    /// @param[in] p_part Required live model handle of the documented class.
    /// @param[in] p_name Required set name.
    /// @param[in] p_indices Int64 zero-based node rows for node sets; element labels for element sets.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Part_add_node_set(const torchfea_handle_part *p_part,
                                                                     const char *p_name,
                                                                     const torchfea_handle_tensor *p_indices);

    /// Retains indices of a named node set.
    ///
    /// @param[in] p_part Required live model handle of the documented class.
    /// @param[in] p_name Required set name.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Part_get_node_set(const torchfea_handle_part *p_part,
                                                                     const char *p_name,
                                                                     torchfea_handle_tensor **p_out_tensor);

    /// Adds or replaces a named element set.
    ///
    /// @param[in] p_part Required live model handle of the documented class.
    /// @param[in] p_name Required set name.
    /// @param[in] p_indices Int64 zero-based node rows for node sets; element labels for element sets.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Part_add_element_set(
        const torchfea_handle_part *p_part, const char *p_name, const torchfea_handle_tensor *p_indices);

    /// Retains indices of a named element set.
    ///
    /// @param[in] p_part Required live model handle of the documented class.
    /// @param[in] p_name Required set name.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Part_get_element_set(
        const torchfea_handle_part *p_part, const char *p_name, torchfea_handle_tensor **p_out_tensor);

    /// Deletes a part node set.
    ///
    /// @param[in] p_part Required live model handle of the documented class.
    /// @param[in] p_name Required registry name.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Part_delete_node_set(const torchfea_handle_part *p_part,
                                                                        const char *p_name);

    /// Deletes a part element set.
    ///
    /// @param[in] p_part Required live model handle of the documented class.
    /// @param[in] p_name Required registry name.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Part_delete_element_set(const torchfea_handle_part *p_part,
                                                                           const char *p_name);

    /// Deletes a part element.
    ///
    /// @param[in] p_part Required live model handle of the documented class.
    /// @param[in] p_name Required registry name.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Part_delete_element(const torchfea_handle_part *p_part,
                                                                       const char *p_name);

    /// Deletes a part surface set.
    ///
    /// @param[in] p_part Required live model handle of the documented class.
    /// @param[in] p_name Required registry name.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Part_delete_surface_set(const torchfea_handle_part *p_part,
                                                                           const char *p_name);

    /// Adds a surface selection from element labels and local face numbers.
    ///
    /// @param[in] p_part Required live model handle of the documented class.
    /// @param[in] p_name Required surface set name.
    /// @param[in] p_element_labels Element-label Tensor per face group; not local element rows.
    /// @param[in] p_face_indices Zero-based local face number per group.
    /// @param[in] p_group_count Number of face groups; both arrays may be NULL when zero.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Part_add_surface_set(const torchfea_handle_part *p_part,
                                           const char *p_name,
                                           const torchfea_handle_tensor *const *p_element_labels,
                                           const int64_t *p_face_indices,
                                           size_t p_group_count);

    /// Initializes element geometry and named surface blocks.
    ///
    /// @param[in] p_part Required live model handle of the documented class.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Part_initialize(const torchfea_handle_part *p_part);

    /// Merges compatible element blocks in caller order.
    ///
    /// @param[in] p_part Required live model handle of the documented class.
    /// @param[in] p_names Ordered names of blocks with the same concrete type.
    /// @param[in] p_count Number of source blocks.
    /// @param[in] p_new_name Destination block name.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Part_merge_elements(const torchfea_handle_part *p_part,
                                                                       const char *const *p_names,
                                                                       size_t p_count,
                                                                       const char *p_new_name);

    /// Converts linear solid blocks using shared edge midpoint nodes.
    ///
    /// @param[in] p_part Required live model handle of the documented class.
    /// @param[in] p_names Ordered source linear block names.
    /// @param[in] p_new_names Corresponding quadratic block names.
    /// @param[in] p_count Number of source and destination names.
    /// @param[in] p_update_node_sets Include midpoint nodes when both endpoints belong to a node set.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Part_convert_linear_to_quadratic_elements(const torchfea_handle_part *p_part,
                                                                const char *const *p_names,
                                                                const char *const *p_new_names,
                                                                size_t p_count,
                                                                int p_update_node_sets);

    /// Creates a C3D4 object.
    ///
    /// @param[in] p_labels Unique element labels [element], int64.
    /// @param[in] p_connectivity Zero-based node rows [element, local_node], int64.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_c3d4(const torchfea_handle_tensor *p_labels,
                                                      const torchfea_handle_tensor *p_connectivity,
                                                      torchfea_handle_c3d4 **p_out_object);

    /// Releases a C3D4 handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned C3D4 handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_c3d4(torchfea_handle_c3d4 *p_object);

    /// Creates a C3D10 object.
    ///
    /// @param[in] p_labels Unique element labels [element], int64.
    /// @param[in] p_connectivity Zero-based node rows [element, local_node], int64.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_c3d10(const torchfea_handle_tensor *p_labels,
                                                       const torchfea_handle_tensor *p_connectivity,
                                                       torchfea_handle_c3d10 **p_out_object);

    /// Releases a C3D10 handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned C3D10 handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_c3d10(torchfea_handle_c3d10 *p_object);

    /// Creates a C3D6 object.
    ///
    /// @param[in] p_labels Unique element labels [element], int64.
    /// @param[in] p_connectivity Zero-based node rows [element, local_node], int64.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_c3d6(const torchfea_handle_tensor *p_labels,
                                                      const torchfea_handle_tensor *p_connectivity,
                                                      torchfea_handle_c3d6 **p_out_object);

    /// Releases a C3D6 handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned C3D6 handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_c3d6(torchfea_handle_c3d6 *p_object);

    /// Creates a C3D15 object.
    ///
    /// @param[in] p_labels Unique element labels [element], int64.
    /// @param[in] p_connectivity Zero-based node rows [element, local_node], int64.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_c3d15(const torchfea_handle_tensor *p_labels,
                                                       const torchfea_handle_tensor *p_connectivity,
                                                       torchfea_handle_c3d15 **p_out_object);

    /// Releases a C3D15 handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned C3D15 handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_c3d15(torchfea_handle_c3d15 *p_object);

    /// Creates a C3D8 object.
    ///
    /// @param[in] p_labels Unique element labels [element], int64.
    /// @param[in] p_connectivity Zero-based node rows [element, local_node], int64.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_c3d8(const torchfea_handle_tensor *p_labels,
                                                      const torchfea_handle_tensor *p_connectivity,
                                                      torchfea_handle_c3d8 **p_out_object);

    /// Releases a C3D8 handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned C3D8 handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_c3d8(torchfea_handle_c3d8 *p_object);

    /// Creates a C3D20 object.
    ///
    /// @param[in] p_labels Unique element labels [element], int64.
    /// @param[in] p_connectivity Zero-based node rows [element, local_node], int64.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_c3d20(const torchfea_handle_tensor *p_labels,
                                                       const torchfea_handle_tensor *p_connectivity,
                                                       torchfea_handle_c3d20 **p_out_object);

    /// Releases a C3D20 handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned C3D20 handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_c3d20(torchfea_handle_c3d20 *p_object);

    /// Assigns a shared material to a solid block or subset.
    ///
    /// @param[in] p_element Required live model handle of the documented class.
    /// @param[in] p_material Required live model handle of the documented class.
    /// @param[in] p_name Material assignment name, or NULL for an automatic name.
    /// @param[in] p_element_indices Optional zero-based local element rows for a subset; NULL selects the
    /// entire block.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_BaseElement_set_materials(const torchfea_handle_base_element *p_element,
                                                const torchfea_handle_materials_base *p_material,
                                                const char *p_name,
                                                const torchfea_handle_tensor *p_element_indices);

    /// Retains an assigned material.
    ///
    /// @param[in] p_element Required live model handle of the documented class.
    /// @param[in] p_name Required material assignment name.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_BaseElement_get_material(const torchfea_handle_base_element *p_element,
                                               const char *p_name,
                                               torchfea_handle_materials_base **p_out_object);

    /// Deletes one or all material assignments.
    ///
    /// @param[in] p_element Required live model handle of the documented class.
    /// @param[in] p_name Assignment name; NULL clears every assignment.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_BaseElement_delete_material(
        const torchfea_handle_base_element *p_element, const char *p_name);

    /// Stores a differentiable density Tensor.
    ///
    /// @param[in] p_element Required live model handle of the documented class.
    /// @param[in] p_density Mass density scalar or per-element Tensor.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_BaseElement_set_density(
        const torchfea_handle_base_element *p_element, const torchfea_handle_tensor *p_density);

    /// Retains the assigned density Tensor.
    ///
    /// @param[in] p_element Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_BaseElement_get_density(
        const torchfea_handle_base_element *p_element, torchfea_handle_tensor **p_out_tensor);

    /// Creates a LinearElastic object.
    ///
    /// @param[in] p_E Live E material parameter; scalar or native broadcast shape.
    /// @param[in] p_nu Live nu material parameter; scalar or native broadcast shape.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_create_linear_elastic(const torchfea_handle_tensor *p_E,
                                   const torchfea_handle_tensor *p_nu,
                                   torchfea_handle_linear_elastic **p_out_object);

    /// Releases a LinearElastic handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned LinearElastic handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_linear_elastic(torchfea_handle_linear_elastic *p_object);

    /// Retains the live E material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_LinearElastic_get_e(
        const torchfea_handle_linear_elastic *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable E material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_LinearElastic_set_e(
        const torchfea_handle_linear_elastic *p_object, const torchfea_handle_tensor *p_value);

    /// Retains the live nu material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_LinearElastic_get_nu(
        const torchfea_handle_linear_elastic *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable nu material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_LinearElastic_set_nu(
        const torchfea_handle_linear_elastic *p_object, const torchfea_handle_tensor *p_value);

    /// Creates a NeoHookean object.
    ///
    /// @param[in] p_mu Live mu material parameter; scalar or native broadcast shape.
    /// @param[in] p_kappa Live kappa material parameter; scalar or native broadcast shape.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_neo_hookean(const torchfea_handle_tensor *p_mu,
                                                             const torchfea_handle_tensor *p_kappa,
                                                             torchfea_handle_neo_hookean **p_out_object);

    /// Releases a NeoHookean handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned NeoHookean handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_neo_hookean(torchfea_handle_neo_hookean *p_object);

    /// Retains the live mu material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_NeoHookean_get_mu(
        const torchfea_handle_neo_hookean *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable mu material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_NeoHookean_set_mu(
        const torchfea_handle_neo_hookean *p_object, const torchfea_handle_tensor *p_value);

    /// Retains the live kappa material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_NeoHookean_get_kappa(
        const torchfea_handle_neo_hookean *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable kappa material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_NeoHookean_set_kappa(
        const torchfea_handle_neo_hookean *p_object, const torchfea_handle_tensor *p_value);

    /// Creates a NeoHookeanLnJ object.
    ///
    /// @param[in] p_mu Live mu material parameter; scalar or native broadcast shape.
    /// @param[in] p_kappa Live kappa material parameter; scalar or native broadcast shape.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_create_neo_hookean_lnj(const torchfea_handle_tensor *p_mu,
                                    const torchfea_handle_tensor *p_kappa,
                                    torchfea_handle_neo_hookean_lnj **p_out_object);

    /// Releases a NeoHookeanLnJ handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned NeoHookeanLnJ handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_neo_hookean_lnj(torchfea_handle_neo_hookean_lnj *p_object);

    /// Retains the live mu material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_NeoHookeanLnJ_get_mu(
        const torchfea_handle_neo_hookean_lnj *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable mu material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_NeoHookeanLnJ_set_mu(
        const torchfea_handle_neo_hookean_lnj *p_object, const torchfea_handle_tensor *p_value);

    /// Retains the live kappa material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_NeoHookeanLnJ_get_kappa(
        const torchfea_handle_neo_hookean_lnj *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable kappa material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_NeoHookeanLnJ_set_kappa(
        const torchfea_handle_neo_hookean_lnj *p_object, const torchfea_handle_tensor *p_value);

    /// Creates a MooneyRivlin object.
    ///
    /// @param[in] p_c10 Live c10 material parameter; scalar or native broadcast shape.
    /// @param[in] p_c01 Live c01 material parameter; scalar or native broadcast shape.
    /// @param[in] p_kappa Live kappa material parameter; scalar or native broadcast shape.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_mooney_rivlin(const torchfea_handle_tensor *p_c10,
                                                               const torchfea_handle_tensor *p_c01,
                                                               const torchfea_handle_tensor *p_kappa,
                                                               torchfea_handle_mooney_rivlin **p_out_object);

    /// Releases a MooneyRivlin handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned MooneyRivlin handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_mooney_rivlin(torchfea_handle_mooney_rivlin *p_object);

    /// Retains the live c10 material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_MooneyRivlin_get_c10(
        const torchfea_handle_mooney_rivlin *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable c10 material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_MooneyRivlin_set_c10(
        const torchfea_handle_mooney_rivlin *p_object, const torchfea_handle_tensor *p_value);

    /// Retains the live c01 material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_MooneyRivlin_get_c01(
        const torchfea_handle_mooney_rivlin *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable c01 material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_MooneyRivlin_set_c01(
        const torchfea_handle_mooney_rivlin *p_object, const torchfea_handle_tensor *p_value);

    /// Retains the live kappa material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_MooneyRivlin_get_kappa(
        const torchfea_handle_mooney_rivlin *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable kappa material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_MooneyRivlin_set_kappa(
        const torchfea_handle_mooney_rivlin *p_object, const torchfea_handle_tensor *p_value);

    /// Creates a Yeoh object.
    ///
    /// @param[in] p_c1 Live c1 material parameter; scalar or native broadcast shape.
    /// @param[in] p_c2 Live c2 material parameter; scalar or native broadcast shape.
    /// @param[in] p_c3 Live c3 material parameter; scalar or native broadcast shape.
    /// @param[in] p_kappa Live kappa material parameter; scalar or native broadcast shape.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_yeoh(const torchfea_handle_tensor *p_c1,
                                                      const torchfea_handle_tensor *p_c2,
                                                      const torchfea_handle_tensor *p_c3,
                                                      const torchfea_handle_tensor *p_kappa,
                                                      torchfea_handle_yeoh **p_out_object);

    /// Releases a Yeoh handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned Yeoh handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_yeoh(torchfea_handle_yeoh *p_object);

    /// Retains the live c1 material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Yeoh_get_c1(const torchfea_handle_yeoh *p_object,
                                                               torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable c1 material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Yeoh_set_c1(const torchfea_handle_yeoh *p_object,
                                                               const torchfea_handle_tensor *p_value);

    /// Retains the live c2 material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Yeoh_get_c2(const torchfea_handle_yeoh *p_object,
                                                               torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable c2 material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Yeoh_set_c2(const torchfea_handle_yeoh *p_object,
                                                               const torchfea_handle_tensor *p_value);

    /// Retains the live c3 material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Yeoh_get_c3(const torchfea_handle_yeoh *p_object,
                                                               torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable c3 material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Yeoh_set_c3(const torchfea_handle_yeoh *p_object,
                                                               const torchfea_handle_tensor *p_value);

    /// Retains the live kappa material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Yeoh_get_kappa(const torchfea_handle_yeoh *p_object,
                                                                  torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable kappa material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Yeoh_set_kappa(const torchfea_handle_yeoh *p_object,
                                                                  const torchfea_handle_tensor *p_value);

    /// Creates a Gent object.
    ///
    /// @param[in] p_mu Live mu material parameter; scalar or native broadcast shape.
    /// @param[in] p_Jm Live Jm material parameter; scalar or native broadcast shape.
    /// @param[in] p_kappa Live kappa material parameter; scalar or native broadcast shape.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_gent(const torchfea_handle_tensor *p_mu,
                                                      const torchfea_handle_tensor *p_Jm,
                                                      const torchfea_handle_tensor *p_kappa,
                                                      torchfea_handle_gent **p_out_object);

    /// Releases a Gent handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned Gent handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_gent(torchfea_handle_gent *p_object);

    /// Retains the live mu material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Gent_get_mu(const torchfea_handle_gent *p_object,
                                                               torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable mu material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Gent_set_mu(const torchfea_handle_gent *p_object,
                                                               const torchfea_handle_tensor *p_value);

    /// Retains the live Jm material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Gent_get_jm(const torchfea_handle_gent *p_object,
                                                               torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable Jm material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Gent_set_jm(const torchfea_handle_gent *p_object,
                                                               const torchfea_handle_tensor *p_value);

    /// Retains the live kappa material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Gent_get_kappa(const torchfea_handle_gent *p_object,
                                                                  torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable kappa material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Gent_set_kappa(const torchfea_handle_gent *p_object,
                                                                  const torchfea_handle_tensor *p_value);

    /// Creates a ArrudaBoyce object.
    ///
    /// @param[in] p_mu Live mu material parameter; scalar or native broadcast shape.
    /// @param[in] p_N Live N material parameter; scalar or native broadcast shape.
    /// @param[in] p_kappa Live kappa material parameter; scalar or native broadcast shape.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_arruda_boyce(const torchfea_handle_tensor *p_mu,
                                                              const torchfea_handle_tensor *p_N,
                                                              const torchfea_handle_tensor *p_kappa,
                                                              torchfea_handle_arruda_boyce **p_out_object);

    /// Releases a ArrudaBoyce handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned ArrudaBoyce handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_arruda_boyce(torchfea_handle_arruda_boyce *p_object);

    /// Retains the live mu material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ArrudaBoyce_get_mu(
        const torchfea_handle_arruda_boyce *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable mu material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ArrudaBoyce_set_mu(
        const torchfea_handle_arruda_boyce *p_object, const torchfea_handle_tensor *p_value);

    /// Retains the live N material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ArrudaBoyce_get_n(
        const torchfea_handle_arruda_boyce *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable N material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ArrudaBoyce_set_n(
        const torchfea_handle_arruda_boyce *p_object, const torchfea_handle_tensor *p_value);

    /// Retains the live kappa material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ArrudaBoyce_get_kappa(
        const torchfea_handle_arruda_boyce *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable kappa material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ArrudaBoyce_set_kappa(
        const torchfea_handle_arruda_boyce *p_object, const torchfea_handle_tensor *p_value);

    /// Creates a Ogden object.
    ///
    /// @param[in] p_mu Live mu material parameter; scalar or native broadcast shape.
    /// @param[in] p_alpha Live alpha material parameter; scalar or native broadcast shape.
    /// @param[in] p_kappa Live kappa material parameter; scalar or native broadcast shape.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_ogden(const torchfea_handle_tensor *p_mu,
                                                       const torchfea_handle_tensor *p_alpha,
                                                       const torchfea_handle_tensor *p_kappa,
                                                       torchfea_handle_ogden **p_out_object);

    /// Releases a Ogden handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned Ogden handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_ogden(torchfea_handle_ogden *p_object);

    /// Retains the live mu material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Ogden_get_mu(const torchfea_handle_ogden *p_object,
                                                                torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable mu material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Ogden_set_mu(const torchfea_handle_ogden *p_object,
                                                                const torchfea_handle_tensor *p_value);

    /// Retains the live alpha material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Ogden_get_alpha(const torchfea_handle_ogden *p_object,
                                                                   torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable alpha material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Ogden_set_alpha(const torchfea_handle_ogden *p_object,
                                                                   const torchfea_handle_tensor *p_value);

    /// Retains the live kappa material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Ogden_get_kappa(const torchfea_handle_ogden *p_object,
                                                                   torchfea_handle_tensor **p_out_tensor);

    /// Stores a differentiable kappa material parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Ogden_set_kappa(const torchfea_handle_ogden *p_object,
                                                                   const torchfea_handle_tensor *p_value);

    /// Evaluates reference-volume strain energy density [quadrature_point, element].
    ///
    /// @param[in] p_material Required live model handle of the documented class.
    /// @param[in] p_f Deformation gradient [quadrature_point, element, 3, 3].
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_MaterialsBase_strain_energy_density_c3(
        const torchfea_handle_materials_base *p_material,
        const torchfea_handle_tensor *p_f,
        torchfea_handle_tensor **p_out_tensor);

    /// Evaluates native stress and consistent material tangent with the kernel index order.
    ///
    /// @param[in] p_material Required live model handle of the documented class.
    /// @param[in] p_f Deformation gradient [quadrature_point, element, 3, 3].
    /// @param[out] p_out_stress Required output; owned handle on success, NULL on failure.
    /// @param[out] p_out_tangent Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_MaterialsBase_material_constitutive_c3(
        const torchfea_handle_materials_base *p_material,
        const torchfea_handle_tensor *p_f,
        torchfea_handle_tensor **p_out_stress,
        torchfea_handle_tensor **p_out_tangent);

    /// Creates a BoundaryCondition object.
    ///
    /// @param[in] p_instance_name Instance name.
    /// @param[in] p_node_set Part node set name.
    /// @param[in] p_dofs Zero-based Cartesian component indices.
    /// @param[in] p_dof_count Number of constrained components.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_create_boundary_condition(const char *p_instance_name,
                                       const char *p_node_set,
                                       const int64_t *p_dofs,
                                       size_t p_dof_count,
                                       torchfea_handle_boundary_condition **p_out_object);

    /// Releases a BoundaryCondition handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned BoundaryCondition handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_destroy_boundary_condition(torchfea_handle_boundary_condition *p_object);

    /// Creates a BoundaryConditionRp object.
    ///
    /// @param[in] p_rp_name Reference point name.
    /// @param[in] p_dofs Zero-based translation/rotation component indices, 0 through 5.
    /// @param[in] p_dof_count Number of constrained components.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_create_boundary_condition_rp(const char *p_rp_name,
                                          const int64_t *p_dofs,
                                          size_t p_dof_count,
                                          torchfea_handle_boundary_condition_rp **p_out_object);

    /// Releases a BoundaryConditionRp handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned BoundaryConditionRp handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_destroy_boundary_condition_rp(torchfea_handle_boundary_condition_rp *p_object);

    /// Creates a Couple object.
    ///
    /// @param[in] p_instance_name Instance name.
    /// @param[in] p_node_set Part node set name.
    /// @param[in] p_rp_name Reference point name.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_couple(const char *p_instance_name,
                                                        const char *p_node_set,
                                                        const char *p_rp_name,
                                                        torchfea_handle_couple **p_out_object);

    /// Releases a Couple handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned Couple handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_couple(torchfea_handle_couple *p_object);

    /// Creates a Pressure object.
    ///
    /// @param[in] p_instance_name Loaded instance name.
    /// @param[in] p_surface_set Part surface set name.
    /// @param[in] p_pressure Follower pressure in force per deformed area.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_pressure(const char *p_instance_name,
                                                          const char *p_surface_set,
                                                          double p_pressure,
                                                          torchfea_handle_pressure **p_out_object);

    /// Releases a Pressure handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned Pressure handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_pressure(torchfea_handle_pressure *p_object);

    /// Creates a ConcentrateForce object.
    ///
    /// @param[in] p_rp_name Reference point name.
    /// @param[in] p_force Three Cartesian force components; copied before return.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_concentrate_force(
        const char *p_rp_name, const double *p_force, torchfea_handle_concentrate_force **p_out_object);

    /// Releases a ConcentrateForce handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned ConcentrateForce handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_destroy_concentrate_force(torchfea_handle_concentrate_force *p_object);

    /// Creates a Moment object.
    ///
    /// @param[in] p_rp_name Reference point name.
    /// @param[in] p_moment Three Cartesian moment components; copied before return.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_moment(const char *p_rp_name,
                                                        const double *p_moment,
                                                        torchfea_handle_moment **p_out_object);

    /// Releases a Moment handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned Moment handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_moment(torchfea_handle_moment *p_object);

    /// Creates a BodyForce object.
    ///
    /// @param[in] p_instance_name Instance name.
    /// @param[in] p_element_name Element block name.
    /// @param[in] p_force_density Three force components per unit reference volume.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_body_force(const char *p_instance_name,
                                                            const char *p_element_name,
                                                            const double *p_force_density,
                                                            torchfea_handle_body_force **p_out_object);

    /// Releases a BodyForce handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned BodyForce handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_body_force(torchfea_handle_body_force *p_object);

    /// Creates a PenaltyDof object.
    ///
    /// @param[in] p_object_name Instance or reference point name.
    /// @param[in] p_dof Zero-based penalized coordinate.
    /// @param[in] p_target Target coordinate.
    /// @param[in] p_stiffness Penalty stiffness.
    /// @param[in] p_object_type Registry selector, or NULL for auto.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_penalty_dof(const char *p_object_name,
                                                             int64_t p_dof,
                                                             double p_target,
                                                             double p_stiffness,
                                                             const char *p_object_type,
                                                             torchfea_handle_penalty_dof **p_out_object);

    /// Releases a PenaltyDof handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned PenaltyDof handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_penalty_dof(torchfea_handle_penalty_dof *p_object);

    /// Creates a SpringRpRp object.
    ///
    /// @param[in] p_rp_name1 First reference point name.
    /// @param[in] p_rp_name2 Second reference point name.
    /// @param[in] p_stiffness Axial stiffness.
    /// @param[in] p_rest_length Optional unstretched length; NULL uses initial separation.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_spring_rp_rp(const char *p_rp_name1,
                                                              const char *p_rp_name2,
                                                              double p_stiffness,
                                                              const double *p_rest_length,
                                                              torchfea_handle_spring_rp_rp **p_out_object);

    /// Releases a SpringRpRp handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned SpringRpRp handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_spring_rp_rp(torchfea_handle_spring_rp_rp *p_object);

    /// Creates a SpringRpPoint object.
    ///
    /// @param[in] p_rp_name Moving reference point name.
    /// @param[in] p_point Fixed Cartesian point [3].
    /// @param[in] p_stiffness Axial stiffness.
    /// @param[in] p_rest_length Optional unstretched length; NULL uses initial separation.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_create_spring_rp_point(const char *p_rp_name,
                                    const double *p_point,
                                    double p_stiffness,
                                    const double *p_rest_length,
                                    torchfea_handle_spring_rp_point **p_out_object);

    /// Releases a SpringRpPoint handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned SpringRpPoint handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_spring_rp_point(torchfea_handle_spring_rp_point *p_object);

    /// Creates a SphericalJoint object.
    ///
    /// @param[in] p_rp_name1 First reference point name.
    /// @param[in] p_rp_name2 Second reference point name.
    /// @param[in] p_connection_point Initial global anchor [3].
    /// @param[in] p_stiffness Finite positive penalty stiffness.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_create_spherical_joint(const char *p_rp_name1,
                                    const char *p_rp_name2,
                                    const torchfea_handle_tensor *p_connection_point,
                                    double p_stiffness,
                                    torchfea_handle_spherical_joint **p_out_object);

    /// Releases a SphericalJoint handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned SphericalJoint handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_spherical_joint(torchfea_handle_spherical_joint *p_object);

    /// Creates a SingleDoFJoint object.
    ///
    /// @param[in] p_rp_name1 First reference point name.
    /// @param[in] p_rp_name2 Second reference point name.
    /// @param[in] p_connection_point Initial global anchor [3].
    /// @param[in] p_free_direction Allowed translation/rotation direction [6].
    /// @param[in] p_stiffness Finite positive penalty stiffness.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_create_single_dof_joint(const char *p_rp_name1,
                                     const char *p_rp_name2,
                                     const torchfea_handle_tensor *p_connection_point,
                                     const torchfea_handle_tensor *p_free_direction,
                                     double p_stiffness,
                                     torchfea_handle_single_dof_joint **p_out_object);

    /// Releases a SingleDoFJoint handle; model registrations retain their own references.
    ///
    /// @param[in] p_object Owned SingleDoFJoint handle; NULL is allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_destroy_single_dof_joint(torchfea_handle_single_dof_joint *p_object);

    /// Initializes Contact settings.
    ///
    /// @param[out] p_out_options Required settings output, initialized to native defaults.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_options_contact_default(torchfea_options_contact *p_out_options);

    /// Creates a Contact load.
    ///
    /// @param[in] p_instance_name1 First instance name.
    /// @param[in] p_surface_name1 First surface set name.
    /// @param[in] p_instance_name2 Second instance name.
    /// @param[in] p_surface_name2 Second surface set name.
    /// @param[in] p_options Optional initialized settings; NULL selects native defaults.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_contact(const char *p_instance_name1,
                                                         const char *p_surface_name1,
                                                         const char *p_instance_name2,
                                                         const char *p_surface_name2,
                                                         const torchfea_options_contact *p_options,
                                                         torchfea_handle_contact **p_out_object);

    /// Releases a Contact handle.
    ///
    /// @param[in] p_object Owned contact handle; NULL allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_contact(torchfea_handle_contact *p_object);

    /// Initializes ContactSelf settings.
    ///
    /// @param[out] p_out_options Required settings output, initialized to native defaults.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_options_contact_self_default(torchfea_options_contact *p_out_options);

    /// Creates a ContactSelf load.
    ///
    /// @param[in] p_instance_name1 First instance name.
    /// @param[in] p_surface_name1 First surface set name.
    /// @param[in] p_options Optional initialized settings; NULL selects native defaults.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_contact_self(const char *p_instance_name1,
                                                              const char *p_surface_name1,
                                                              const torchfea_options_contact *p_options,
                                                              torchfea_handle_contact_self **p_out_object);

    /// Releases a ContactSelf handle.
    ///
    /// @param[in] p_object Owned contact handle; NULL allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_contact_self(torchfea_handle_contact_self *p_object);

    /// Retains the live penalty_distance_f contact parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ContactBase_get_penalty_distance_f(
        const torchfea_handle_contact_base *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Updates the differentiable penalty_distance_f contact parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ContactBase_set_penalty_distance_f(
        const torchfea_handle_contact_base *p_object, const torchfea_handle_tensor *p_value);

    /// Retains the live penalty_factor_f contact parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ContactBase_get_penalty_factor_f(
        const torchfea_handle_contact_base *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Updates the differentiable penalty_factor_f contact parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ContactBase_set_penalty_factor_f(
        const torchfea_handle_contact_base *p_object, const torchfea_handle_tensor *p_value);

    /// Retains the live penalty_start_g contact parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ContactBase_get_penalty_start_g(
        const torchfea_handle_contact_base *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Updates the differentiable penalty_start_g contact parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ContactBase_set_penalty_start_g(
        const torchfea_handle_contact_base *p_object, const torchfea_handle_tensor *p_value);

    /// Retains the live penalty_end_g contact parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ContactBase_get_penalty_end_g(
        const torchfea_handle_contact_base *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Updates the differentiable penalty_end_g contact parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ContactBase_set_penalty_end_g(
        const torchfea_handle_contact_base *p_object, const torchfea_handle_tensor *p_value);

    /// Retains the live penalty_threshold_h contact parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ContactBase_get_penalty_threshold_h(
        const torchfea_handle_contact_base *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Updates the differentiable penalty_threshold_h contact parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ContactBase_set_penalty_threshold_h(
        const torchfea_handle_contact_base *p_object, const torchfea_handle_tensor *p_value);

    /// Retains the live penalty_ratio_h contact parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ContactBase_get_penalty_ratio_h(
        const torchfea_handle_contact_base *p_object, torchfea_handle_tensor **p_out_tensor);

    /// Updates the differentiable penalty_ratio_h contact parameter.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_value Required live Tensor; storage and autograd history are retained.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ContactBase_set_penalty_ratio_h(
        const torchfea_handle_contact_base *p_object, const torchfea_handle_tensor *p_value);

    /// Sets the continuation factor of a continuous load.
    ///
    /// @param[in] p_object Required live model handle of the documented class.
    /// @param[in] p_factor Load continuation multiplier.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_ContinuousLoad_set_continuation_factor(
        const torchfea_handle_continuous_load *p_object, double p_factor);

    /// Creates a T3 surface block.
    ///
    /// @param[in] p_connectivity Zero-based node rows [face, local_node], int64.
    /// @param[out] p_out_surface Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_t3(const torchfea_handle_tensor *p_connectivity,
                                                    torchfea_handle_t3 **p_out_surface);

    /// Releases a T3 surface handle.
    ///
    /// @param[in] p_surface Owned surface handle; NULL allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_t3(torchfea_handle_t3 *p_surface);

    /// Creates a T6 surface block.
    ///
    /// @param[in] p_connectivity Zero-based node rows [face, local_node], int64.
    /// @param[out] p_out_surface Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_t6(const torchfea_handle_tensor *p_connectivity,
                                                    torchfea_handle_t6 **p_out_surface);

    /// Releases a T6 surface handle.
    ///
    /// @param[in] p_surface Owned surface handle; NULL allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_t6(torchfea_handle_t6 *p_surface);

    /// Creates a Q4 surface block.
    ///
    /// @param[in] p_connectivity Zero-based node rows [face, local_node], int64.
    /// @param[out] p_out_surface Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_q4(const torchfea_handle_tensor *p_connectivity,
                                                    torchfea_handle_q4 **p_out_surface);

    /// Releases a Q4 surface handle.
    ///
    /// @param[in] p_surface Owned surface handle; NULL allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_q4(torchfea_handle_q4 *p_surface);

    /// Creates a Q8 surface block.
    ///
    /// @param[in] p_connectivity Zero-based node rows [face, local_node], int64.
    /// @param[out] p_out_surface Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_q8(const torchfea_handle_tensor *p_connectivity,
                                                    torchfea_handle_q8 **p_out_surface);

    /// Releases a Q8 surface handle.
    ///
    /// @param[in] p_surface Owned surface handle; NULL allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_destroy_q8(torchfea_handle_q8 *p_surface);

    /// Binds surface interpolation to the part node coordinates.
    ///
    /// @param[in] p_surface Live surface block.
    /// @param[in] p_part Required live model handle of the documented class.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_BaseSurface_initialize(
        const torchfea_handle_base_surface *p_surface, const torchfea_handle_part *p_part);

    /// Evaluates gaussian points position at surface quadrature points.
    ///
    /// @param[in] p_surface Initialized surface block.
    /// @param[in] p_nodes Reference or deformed nodal positions [node, xyz].
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_BaseSurface_gaussian_points_position(const torchfea_handle_base_surface *p_surface,
                                                           const torchfea_handle_tensor *p_nodes,
                                                           torchfea_handle_tensor **p_out_tensor);

    /// Evaluates get gaussian normal at surface quadrature points.
    ///
    /// @param[in] p_surface Initialized surface block.
    /// @param[in] p_nodes Reference or deformed nodal positions [node, xyz].
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_BaseSurface_get_gaussian_normal(const torchfea_handle_base_surface *p_surface,
                                                      const torchfea_handle_tensor *p_nodes,
                                                      torchfea_handle_tensor **p_out_tensor);

    /// Returns trimesh node indices.
    ///
    /// @param[in] p_surface Live surface block.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_BaseSurface_trimesh(
        const torchfea_handle_base_surface *p_surface, torchfea_handle_tensor **p_out_tensor);

    /// Returns surf elems circ node indices.
    ///
    /// @param[in] p_surface Live surface block.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_BaseSurface_surf_elems_circ(
        const torchfea_handle_base_surface *p_surface, torchfea_handle_tensor **p_out_tensor);

    /// Evaluates shape values and first/second local-coordinate derivatives.
    ///
    /// @param[in] p_surface Initialized surface block.
    /// @param[in] p_coordinates Local coordinates with last axis of length two.
    /// @param[out] p_out_shape Required output; owned handle on success, NULL on failure.
    /// @param[out] p_out_gradient Required output; owned handle on success, NULL on failure.
    /// @param[out] p_out_hessian Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_BaseSurface_evaluate_shape_functions(const torchfea_handle_base_surface *p_surface,
                                                           const torchfea_handle_tensor *p_coordinates,
                                                           torchfea_handle_tensor **p_out_shape,
                                                           torchfea_handle_tensor **p_out_gradient,
                                                           torchfea_handle_tensor **p_out_hessian);

    /// Creates an empty source-preserving INP model.
    ///
    /// @param[out] p_out_inp Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_fea_inp(torchfea_handle_fea_inp **p_out_inp);

    /// Read inp using the INP format model.
    ///
    /// @param[in] p_inp Live INP format model.
    /// @param[in] p_path Required UTF-8 path.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_FeaInp_read_inp(const torchfea_handle_fea_inp *p_inp,
                                                                    const char *p_path);

    /// Write inp using the INP format model.
    ///
    /// @param[in] p_inp Live INP format model.
    /// @param[in] p_path Required UTF-8 path.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_FeaInp_write_inp(const torchfea_handle_fea_inp *p_inp,
                                                                     const char *p_path);

    /// Read text using the INP format model.
    ///
    /// @param[in] p_inp Live INP format model.
    /// @param[in] p_text Required UTF-8 text.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_FeaInp_read_text(const torchfea_handle_fea_inp *p_inp,
                                                                     const char *p_text);

    /// Append line using the INP format model.
    ///
    /// @param[in] p_inp Live INP format model.
    /// @param[in] p_line Required UTF-8 line.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_FeaInp_append_line(const torchfea_handle_fea_inp *p_inp,
                                                                       const char *p_line);

    /// Copies the rendered INP source text.
    ///
    /// @param[in] p_inp Live INP model.
    /// @param[out] p_buffer Caller buffer, or NULL with zero capacity to query size.
    /// @param[in] p_capacity Buffer capacity in bytes.
    /// @param[out] p_required Required capacity including NUL, also reported for small buffers.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_FeaInp_to_text(const torchfea_handle_fea_inp *p_inp,
                                                                   char *p_buffer,
                                                                   size_t p_capacity,
                                                                   size_t *p_required);

    /// Imports INP solid parts into a native controller.
    ///
    /// @param[in] p_inp Live parsed solid-mesh INP model.
    /// @param[in] p_create_instances Create identity-transform instances for imported parts.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_FeaInp_to_controller(const torchfea_handle_fea_inp *p_inp,
                                            int p_create_instances,
                                            torchfea_handle_fea_controller **p_out_object);

    /// Creates an editable static INP job from a native controller.
    ///
    /// @param[in] p_controller Required live model handle of the documented class.
    /// @param[in] p_native_interactions Allow ideal connector mappings for penalty joints.
    /// @param[out] p_out_inp Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_FeaInp_from_controller(const torchfea_handle_fea_controller *p_controller,
                                              int p_native_interactions,
                                              torchfea_handle_fea_inp **p_out_inp);

    /// Initializes static solver options.
    ///
    /// @param[out] p_out_options Required native-default settings output.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_options_static_default(torchfea_options_static *p_out_options);

    /// Creates a static Newton solver.
    ///
    /// @param[in] p_options Initialized settings, or NULL for native defaults.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_create_static_implicit_solver(
        const torchfea_options_static *p_options, torchfea_handle_static_implicit_solver **p_out_object);

    /// Releases a static solver handle.
    ///
    /// @param[in] p_solver Owned static solver; NULL allowed.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_destroy_static_implicit_solver(torchfea_handle_static_implicit_solver *p_solver);

    /// Binds a previously initialized assembly and creates fresh initial solver coordinates.
    ///
    /// @param[in] p_solver Required live model handle of the documented class.
    /// @param[in] p_assembly Required live model handle of the documented class.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_StaticImplicitSolver_initialize(
        const torchfea_handle_static_implicit_solver *p_solver, const torchfea_handle_assembly *p_assembly);

    /// Solves using an initialized assembly; controller.solve also assigns model hashes.
    ///
    /// Inspect StaticResult_get_converged() even when this call returns TORCHFEA_OK.
    ///
    /// @param[in] p_solver Required live model handle of the documented class.
    /// @param[in] p_gc0 Optional reduced coordinates; NULL projects retained solver RGC through current
    /// masks.
    /// @param[in] p_need_jacobian Compute load Jacobians when nonzero.
    /// @param[out] p_out_result Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_StaticImplicitSolver_solve(const torchfea_handle_static_implicit_solver *p_solver,
                                                 const torchfea_handle_tensor *p_gc0,
                                                 int p_need_jacobian,
                                                 torchfea_handle_static_result **p_out_result);

    /// Loads a static result without restoring transient sparse factors.
    ///
    /// @param[in] p_path Required UTF-8 NPZ path.
    /// @param[out] p_out_result Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_StaticResult_load(const char *p_path, torchfea_handle_static_result **p_out_result);

    /// Saves a static result archive.
    ///
    /// @param[in] p_result Live static result with a model hash.
    /// @param[in] p_path Required UTF-8 NPZ output path.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_StaticResult_save(const torchfea_handle_static_result *p_result, const char *p_path);

    /// Retains reduced equilibrium coordinates [n_free].
    ///
    /// @param[in] p_result Live static result.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_StaticResult_get_gc(
        const torchfea_handle_static_result *p_result, torchfea_handle_tensor **p_out_tensor);

    /// Replaces result coordinates and invalidates stored tangent factors.
    ///
    /// @param[in] p_result Live static result.
    /// @param[in] p_gc Replacement coordinates [n_free], retaining graph and storage.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_StaticResult_set_gc(
        const torchfea_handle_static_result *p_result, const torchfea_handle_tensor *p_gc);

    /// Reports static convergence.
    ///
    /// @param[in] p_result Live static result.
    /// @param[out] p_out_converged One if the requested final load was reached; zero otherwise.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_StaticResult_get_converged(
        const torchfea_handle_static_result *p_result, int *p_out_converged);

    /// Copies a result work condition while retaining its Tensor graphs.
    ///
    /// @param[in] p_result Live static result.
    /// @param[out] p_out_object Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_StaticResult_get_work_conditions(
        const torchfea_handle_static_result *p_result, torchfea_handle_work_condition **p_out_object);

    /// Copies the result model hash, or an empty string if absent.
    ///
    /// @param[in] p_result Live static result.
    /// @param[out] p_buffer Caller buffer, or NULL with zero capacity to query size.
    /// @param[in] p_capacity Buffer capacity in bytes.
    /// @param[out] p_required Required capacity including NUL, also reported for small buffers.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_StaticResult_get_model_hash(
        const torchfea_handle_static_result *p_result, char *p_buffer, size_t p_capacity, size_t *p_required);

    /// Retains a displacement/load Jacobian [n_free, load_parameter_count].
    ///
    /// @param[in] p_result Live static result with computed Jacobians.
    /// @param[in] p_load_name Load registry name.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_StaticResult_get_jacobian(const torchfea_handle_static_result *p_result,
                                                const char *p_load_name,
                                                torchfea_handle_tensor **p_out_tensor);

    /// Releases cached stiffness and direct factors.
    ///
    /// @param[in] p_result Live result.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_StaticResult_remove_stored_factorization(const torchfea_handle_static_result *p_result);

    /// Computes equilibrium displacement derivatives with respect to load parameters.
    ///
    /// Temporarily substituted load parameters are restored so caller-owned upstream
    /// Tensor graphs remain available after this call.
    ///
    /// @param[in] p_solver Required live model handle of the documented class.
    /// @param[in] p_result Equilibrium state; Jacobians are stored on this result.
    /// @param[in] p_load_names Ordered load names; NULL with zero count selects all loads.
    /// @param[in] p_load_count Number of names, or zero for all loads.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_StaticImplicitSolver_get_jacobian(
        const torchfea_handle_static_implicit_solver *p_solver,
        const torchfea_handle_static_result *p_result,
        const char *const *p_load_names,
        size_t p_load_count);

    /// Computes the native displacement adjoint sensitivity.
    ///
    /// The returned detached gradient has the design shape. An independent AD engine
    /// can use it as a VJP seed for its own upstream graph.
    ///
    /// @param[in] p_solver Required live model handle of the documented class.
    /// @param[in] p_result Equilibrium result; native sensitivity cleanup clears its factors and local graph.
    /// @param[in] p_design_vars Design values; the kernel constructs a local differentiation leaf.
    /// @param[in] p_apply Required callback mapping the local leaf to the assembly.
    /// @param[in] p_objective Required scalar objective callback; receives one borrowed result.
    /// @param[in] p_user_data Optional synchronous callback context; never retained or freed.
    /// @param[out] p_out_gradient Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_StaticImplicitSolver_get_sensitivity(
        const torchfea_handle_static_implicit_solver *p_solver,
        const torchfea_handle_static_result *p_result,
        const torchfea_handle_tensor *p_design_vars,
        torchfea_apply_callback p_apply,
        torchfea_objective_callback p_objective,
        void *p_user_data,
        torchfea_handle_tensor **p_out_gradient);

    /// Computes the native single-state displacement/Jacobian adjoint sensitivity.
    ///
    /// @param[in] p_solver Required live model handle of the documented class.
    /// @param[in] p_result Equilibrium result; native sensitivity cleanup clears its factors and local graph.
    /// @param[in] p_design_vars Design values; the kernel constructs a local differentiation leaf.
    /// @param[in] p_load_names Ordered names selecting load Jacobian columns; NULL for an empty list.
    /// @param[in] p_load_count Number of selected names.
    /// @param[in] p_apply Required callback mapping the local leaf to the assembly.
    /// @param[in] p_objective Required scalar objective callback; receives one borrowed result.
    /// @param[in] p_user_data Optional synchronous callback context; never retained or freed.
    /// @param[out] p_out_gradient Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_StaticImplicitSolver_get_jacobian_sensitivity(
        const torchfea_handle_static_implicit_solver *p_solver,
        const torchfea_handle_static_result *p_result,
        const torchfea_handle_tensor *p_design_vars,
        const char *const *p_load_names,
        size_t p_load_count,
        torchfea_apply_callback p_apply,
        torchfea_objective_callback p_objective,
        void *p_user_data,
        torchfea_handle_tensor **p_out_gradient);

    /// Computes a combined objective sensitivity over multiple work conditions.
    ///
    /// Callbacks that change load parameters run against each state work condition.
    /// The objective receives all states in the same order as p_results.
    ///
    /// @param[in] p_solver Required live model handle of the documented class.
    /// @param[in] p_results Ordered distinct equilibrium result handles.
    /// @param[in] p_result_count Positive number of equilibrium states.
    /// @param[in] p_design_vars Required live Tensor; storage and autograd history are retained.
    /// @param[in] p_load_names Ordered names selecting load Jacobian columns; NULL for an empty list.
    /// @param[in] p_load_count Number of selected names.
    /// @param[in] p_apply Required callback mapping the local leaf to the assembly.
    /// @param[in] p_objective Required scalar objective callback; receives one borrowed result.
    /// @param[in] p_user_data Optional synchronous callback context; never retained or freed.
    /// @param[out] p_out_gradient Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_StaticImplicitSolver_get_jacobian_sensitivity_multistep(
        const torchfea_handle_static_implicit_solver *p_solver,
        const torchfea_handle_static_result *const *p_results,
        size_t p_result_count,
        const torchfea_handle_tensor *p_design_vars,
        const char *const *p_load_names,
        size_t p_load_count,
        torchfea_apply_callback p_apply,
        torchfea_objective_callback p_objective,
        void *p_user_data,
        torchfea_handle_tensor **p_out_gradient);

    /// Prepares a coordinate leaf for a caller-built objective and first-order implicit VJP.
    ///
    /// @param[in] p_result Equilibrium result whose coordinates will become a fresh local leaf.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_StaticResult_prepare_autograd(
        const torchfea_handle_static_result *p_result, torchfea_handle_tensor **p_out_tensor);

    /// Computes first-order implicit gradients through live caller Tensor graphs.
    ///
    /// Preserves caller upstream graphs by never recursively detaching model objects.
    /// The objective must use the current prepared GC and the result work condition.
    /// The returned detached gradients include explicit design terms and implicit
    /// equilibrium terms. This operation is not a higher-order differentiable solve.
    ///
    /// @param[in] p_solver Required live model handle of the documented class.
    /// @param[in] p_result Equilibrium result prepared with StaticResult_prepare_autograd().
    /// @param[in] p_objective Scalar caller objective built from the prepared GC and live boundary
    /// parameters.
    /// @param[in] p_inputs Live differentiable boundary tensors or original upstream variables.
    /// @param[in] p_input_count Positive number of gradient targets.
    /// @param[in] p_retain_graph Retain the caller objective/residual graph for another VJP.
    /// @param[in] p_derivative_order Must be 1; other orders explicitly return TORCHFEA_UNSUPPORTED.
    /// @param[out] p_out_gradients Required array of input_count slots; owned gradients on success, all NULL
    /// on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_StaticImplicitSolver_get_vjp(const torchfea_handle_static_implicit_solver *p_solver,
                                                   const torchfea_handle_static_result *p_result,
                                                   const torchfea_handle_tensor *p_objective,
                                                   const torchfea_handle_tensor *const *p_inputs,
                                                   size_t p_input_count,
                                                   int p_retain_graph,
                                                   unsigned int p_derivative_order,
                                                   torchfea_handle_tensor **p_out_gradients);

    /// Creates a sparse solver, summing duplicate entries.
    ///
    /// @param[in] p_indices Int64 COO row and column indices [2, nnz].
    /// @param[in] p_values Matrix coefficients [nnz].
    /// @param[in] p_size Square system row count.
    /// @param[in] p_backend auto, pardiso, scipy or cg; NULL selects auto.
    /// @param[out] p_out_solver Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_SparseSolver_from_coo(const torchfea_handle_tensor *p_indices,
                                            const torchfea_handle_tensor *p_values,
                                            int64_t p_size,
                                            const char *p_backend,
                                            torchfea_handle_sparse_solver **p_out_solver);

    /// Prepares reusable direct factors.
    ///
    /// @param[in] p_solver Live sparse solver.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_SparseSolver_factorize(const torchfea_handle_sparse_solver *p_solver);

    /// Solves a vector or column batch, preserving RHS dtype/device for floating inputs.
    ///
    /// @param[in] p_solver Live sparse solver.
    /// @param[in] p_rhs Vector [size] or multiple right-hand sides [size, column].
    /// @param[in] p_initial Optional initial CG solution; NULL selects zero.
    /// @param[in] p_tolerance CG squared relative residual tolerance; ignored for direct solves.
    /// @param[in] p_maximum_iteration CG iteration limit; ignored for direct solves.
    /// @param[out] p_out_tensor Required output; owned handle on success, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_SparseSolver_solve(const torchfea_handle_sparse_solver *p_solver,
                                         const torchfea_handle_tensor *p_rhs,
                                         const torchfea_handle_tensor *p_initial,
                                         double p_tolerance,
                                         int64_t p_maximum_iteration,
                                         torchfea_handle_tensor **p_out_tensor);

    /// Counts the redundant-coordinate blocks in assembly order.
    ///
    /// @param[in] p_assembly Initialized Assembly handle.
    /// @param[out] p_out_count Required count of full-coordinate blocks, zero on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_get_rgc_count(const torchfea_handle_assembly *p_assembly, size_t *p_out_count);

    /// Reconstructs nodal/reference-point coordinates in dependency order.
    ///
    /// @param[in] p_assembly Initialized Assembly handle.
    /// @param[in] p_gc Reduced coordinates [n_free], in assembly dtype/device.
    /// @param[in] p_block_count Output slot count; must equal Assembly_get_rgc_count().
    /// @param[out] p_out_blocks Required block_count slots; owned full-coordinate tensors on success, all
    /// NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_gc_to_rgc(const torchfea_handle_assembly *p_assembly,
                                         const torchfea_handle_tensor *p_gc,
                                         size_t p_block_count,
                                         torchfea_handle_tensor **p_out_blocks);

    /// Packs the free coordinates from full coordinate blocks.
    ///
    /// @param[in] p_assembly Initialized Assembly handle.
    /// @param[in] p_blocks Borrowed full-coordinate Tensors in assembly order.
    /// @param[in] p_block_count Number of blocks; must match the initialized assembly.
    /// @param[out] p_out_tensor Required owned reduced Tensor output, NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Assembly_rgc_to_gc(const torchfea_handle_assembly *p_assembly,
                                         const torchfea_handle_tensor *const *p_blocks,
                                         size_t p_block_count,
                                         torchfea_handle_tensor **p_out_tensor);

    /// Reports the object coordinate rgc index.
    ///
    /// @param[in] p_object Initialized instance, reference point, load, constraint or boundary.
    /// @param[out] p_out_index Required block index or flattened offset; -1 denotes uninitialized, zero on
    /// failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_BaseObj_get_rgc_index(const torchfea_handle_base_obj *p_object, int64_t *p_out_index);

    /// Reports the object coordinate index start.
    ///
    /// @param[in] p_object Initialized instance, reference point, load, constraint or boundary.
    /// @param[out] p_out_index Required block index or flattened offset; -1 denotes uninitialized, zero on
    /// failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_BaseObj_get_index_start(const torchfea_handle_base_obj *p_object, int64_t *p_out_index);

    /// Counts initialized blocks in a named surface selection.
    ///
    /// @param[in] p_part Initialized Part handle.
    /// @param[in] p_name Named surface set.
    /// @param[out] p_out_count Number of initialized surface blocks, zero if missing or on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_Part_get_surface_count(const torchfea_handle_part *p_part,
                                                                          const char *p_name,
                                                                          size_t *p_out_count);

    /// Retains a surface block, including its managed node reference.
    ///
    /// @param[in] p_part Initialized Part handle.
    /// @param[in] p_name Named surface set.
    /// @param[in] p_index Zero-based surface block index.
    /// @param[out] p_out_surface Required retained initialized surface output; NULL on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status
    torchfea_function_Part_get_surface(const torchfea_handle_part *p_part,
                                       const char *p_name,
                                       size_t p_index,
                                       torchfea_handle_base_surface **p_out_surface);

    /// Reports the recorded solver duration.
    ///
    /// @param[in] p_result Live static result.
    /// @param[out] p_out_seconds Elapsed solver time in seconds, zero on failure.
    /// @return TORCHFEA_OK on success; otherwise a status with torchfea_function_Runtime_get_last_error()
    /// diagnostics.
    TORCHFEA_API torchfea_status torchfea_function_StaticResult_get_total_time(
        const torchfea_handle_static_result *p_result, double *p_out_seconds);

    /// Creates a Box object.
    /// @param[in] p_id Id.
    /// @param[in] p_x X.
    /// @param[in] p_y Y.
    /// @param[in] p_z Z.
    /// @param[in] p_dx Dx.
    /// @param[in] p_dy Dy.
    /// @param[in] p_dz Dz.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_create_box(const char *p_id, double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, torchfea_handle_box **p_out_object);
    /// Creates a Wedge object.
    /// @param[in] p_id Id.
    /// @param[in] p_x X.
    /// @param[in] p_y Y.
    /// @param[in] p_z Z.
    /// @param[in] p_dx Dx.
    /// @param[in] p_dy Dy.
    /// @param[in] p_dz Dz.
    /// @param[in] p_ltx Ltx.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_create_wedge(const char *p_id, double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, double p_ltx, torchfea_handle_wedge **p_out_object);
    /// Creates a Cylinder object.
    /// @param[in] p_id Id.
    /// @param[in] p_x X.
    /// @param[in] p_y Y.
    /// @param[in] p_z Z.
    /// @param[in] p_dx Dx.
    /// @param[in] p_dy Dy.
    /// @param[in] p_dz Dz.
    /// @param[in] p_radius Radius.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_create_cylinder(const char *p_id, double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, double p_radius, torchfea_handle_cylinder **p_out_object);
    /// Creates a Sphere object.
    /// @param[in] p_id Id.
    /// @param[in] p_x X.
    /// @param[in] p_y Y.
    /// @param[in] p_z Z.
    /// @param[in] p_radius Radius.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_create_sphere(const char *p_id, double p_x, double p_y, double p_z, double p_radius, torchfea_handle_sphere **p_out_object);
    /// Creates a Cone object.
    /// @param[in] p_id Id.
    /// @param[in] p_x X.
    /// @param[in] p_y Y.
    /// @param[in] p_z Z.
    /// @param[in] p_dx Dx.
    /// @param[in] p_dy Dy.
    /// @param[in] p_dz Dz.
    /// @param[in] p_radius1 Radius1.
    /// @param[in] p_radius2 Radius2.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_create_cone(const char *p_id, double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, double p_radius1, double p_radius2, torchfea_handle_cone **p_out_object);
    /// Creates a Torus object.
    /// @param[in] p_id Id.
    /// @param[in] p_x X.
    /// @param[in] p_y Y.
    /// @param[in] p_z Z.
    /// @param[in] p_major_radius Major radius.
    /// @param[in] p_minor_radius Minor radius.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_create_torus(const char *p_id, double p_x, double p_y, double p_z, double p_major_radius, double p_minor_radius, torchfea_handle_torus **p_out_object);
    /// Creates a StepImport object.
    /// @param[in] p_id Id.
    /// @param[in] p_filename Filename.
    /// @param[in] p_data Data.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_create_step_import(const char *p_id, const char *p_filename, const char *p_data, torchfea_handle_step_import **p_out_object);
    /// Creates a Fuse object.
    /// @param[in] p_id Id.
    /// @param[in] p_object_id Object id.
    /// @param[in] p_tool_id Tool id.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_create_fuse(const char *p_id, const char *p_object_id, const char *p_tool_id, torchfea_handle_fuse **p_out_object);
    /// Creates a Cut object.
    /// @param[in] p_id Id.
    /// @param[in] p_object_id Object id.
    /// @param[in] p_tool_id Tool id.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_create_cut(const char *p_id, const char *p_object_id, const char *p_tool_id, torchfea_handle_cut **p_out_object);
    /// Creates a Intersect object.
    /// @param[in] p_id Id.
    /// @param[in] p_object_id Object id.
    /// @param[in] p_tool_id Tool id.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_create_intersect(const char *p_id, const char *p_object_id, const char *p_tool_id, torchfea_handle_intersect **p_out_object);
    /// Creates a Fragment object.
    /// @param[in] p_id Id.
    /// @param[in] p_object_id Object id.
    /// @param[in] p_tool_id Tool id.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_create_fragment(const char *p_id, const char *p_object_id, const char *p_tool_id, torchfea_handle_fragment **p_out_object);
    /// Creates a Translate object.
    /// @param[in] p_id Id.
    /// @param[in] p_input_id Input id.
    /// @param[in] p_dx Dx.
    /// @param[in] p_dy Dy.
    /// @param[in] p_dz Dz.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_create_translate(const char *p_id, const char *p_input_id, double p_dx, double p_dy, double p_dz, torchfea_handle_translate **p_out_object);
    /// Creates a Rotate object.
    /// @param[in] p_id Id.
    /// @param[in] p_input_id Input id.
    /// @param[in] p_x X.
    /// @param[in] p_y Y.
    /// @param[in] p_z Z.
    /// @param[in] p_ax Ax.
    /// @param[in] p_ay Ay.
    /// @param[in] p_az Az.
    /// @param[in] p_angle Angle.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_create_rotate(const char *p_id, const char *p_input_id, double p_x, double p_y, double p_z, double p_ax, double p_ay, double p_az, double p_angle, torchfea_handle_rotate **p_out_object);
    /// Creates a Dilate object.
    /// @param[in] p_id Id.
    /// @param[in] p_input_id Input id.
    /// @param[in] p_x X.
    /// @param[in] p_y Y.
    /// @param[in] p_z Z.
    /// @param[in] p_sx Sx.
    /// @param[in] p_sy Sy.
    /// @param[in] p_sz Sz.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_create_dilate(const char *p_id, const char *p_input_id, double p_x, double p_y, double p_z, double p_sx, double p_sy, double p_sz, torchfea_handle_dilate **p_out_object);
    /// Creates a Mirror object.
    /// @param[in] p_id Id.
    /// @param[in] p_input_id Input id.
    /// @param[in] p_a A.
    /// @param[in] p_b B.
    /// @param[in] p_c C.
    /// @param[in] p_d D.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_create_mirror(const char *p_id, const char *p_input_id, double p_a, double p_b, double p_c, double p_d, torchfea_handle_mirror **p_out_object);
    /// Creates a CADSetDefinition object.
    /// @param[in] p_name Name.
    /// @param[in] p_kind Kind.
    /// @param[in] p_selector Selector.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_create_cad_set_definition(const char *p_name, const char *p_kind, const char *p_selector, torchfea_handle_cad_set_definition **p_out_object);
    /// Creates a CADHistory object.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_create_cad_history(torchfea_handle_cad_history **p_out_object);
    /// Creates a CADModel object.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_create_cad_model(torchfea_handle_cad_model **p_out_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_cad_operation(torchfea_handle_cad_operation *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_primitive_operation(torchfea_handle_primitive_operation *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_box(torchfea_handle_box *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_wedge(torchfea_handle_wedge *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_cylinder(torchfea_handle_cylinder *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_sphere(torchfea_handle_sphere *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_cone(torchfea_handle_cone *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_torus(torchfea_handle_torus *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_step_import(torchfea_handle_step_import *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_boolean_operation(torchfea_handle_boolean_operation *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_fuse(torchfea_handle_fuse *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_cut(torchfea_handle_cut *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_intersect(torchfea_handle_intersect *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_fragment(torchfea_handle_fragment *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_transform_operation(torchfea_handle_transform_operation *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_translate(torchfea_handle_translate *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_rotate(torchfea_handle_rotate *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_dilate(torchfea_handle_dilate *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_mirror(torchfea_handle_mirror *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_cad_set_definition(torchfea_handle_cad_set_definition *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_cad_history(torchfea_handle_cad_history *p_object);
    /// Releases the retained p_object handle.
    TORCHFEA_API torchfea_status torchfea_destroy_cad_model(torchfea_handle_cad_model *p_object);
    /// Returns the id feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_buffer UTF-8 output buffer, or NULL for a length query.
    /// @param[in] p_capacity Capacity of the output buffer in bytes.
    /// @param[out] p_required Required capacity including the terminator.
    TORCHFEA_API torchfea_status torchfea_function_CADOperation_get_id(const torchfea_handle_cad_operation *p_object, char *p_buffer, size_t p_capacity, size_t *p_required);
    /// Returns the x feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Box_get_x(const torchfea_handle_box *p_object, double *p_out_value);
    /// Updates the x feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_x X.
    TORCHFEA_API torchfea_status torchfea_function_Box_set_x(const torchfea_handle_box *p_object, double p_x);
    /// Returns the y feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Box_get_y(const torchfea_handle_box *p_object, double *p_out_value);
    /// Updates the y feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_y Y.
    TORCHFEA_API torchfea_status torchfea_function_Box_set_y(const torchfea_handle_box *p_object, double p_y);
    /// Returns the z feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Box_get_z(const torchfea_handle_box *p_object, double *p_out_value);
    /// Updates the z feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_z Z.
    TORCHFEA_API torchfea_status torchfea_function_Box_set_z(const torchfea_handle_box *p_object, double p_z);
    /// Returns the dx feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Box_get_dx(const torchfea_handle_box *p_object, double *p_out_value);
    /// Updates the dx feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_dx Dx.
    TORCHFEA_API torchfea_status torchfea_function_Box_set_dx(const torchfea_handle_box *p_object, double p_dx);
    /// Returns the dy feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Box_get_dy(const torchfea_handle_box *p_object, double *p_out_value);
    /// Updates the dy feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_dy Dy.
    TORCHFEA_API torchfea_status torchfea_function_Box_set_dy(const torchfea_handle_box *p_object, double p_dy);
    /// Returns the dz feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Box_get_dz(const torchfea_handle_box *p_object, double *p_out_value);
    /// Updates the dz feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_dz Dz.
    TORCHFEA_API torchfea_status torchfea_function_Box_set_dz(const torchfea_handle_box *p_object, double p_dz);
    /// Returns the x feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Wedge_get_x(const torchfea_handle_wedge *p_object, double *p_out_value);
    /// Updates the x feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_x X.
    TORCHFEA_API torchfea_status torchfea_function_Wedge_set_x(const torchfea_handle_wedge *p_object, double p_x);
    /// Returns the y feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Wedge_get_y(const torchfea_handle_wedge *p_object, double *p_out_value);
    /// Updates the y feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_y Y.
    TORCHFEA_API torchfea_status torchfea_function_Wedge_set_y(const torchfea_handle_wedge *p_object, double p_y);
    /// Returns the z feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Wedge_get_z(const torchfea_handle_wedge *p_object, double *p_out_value);
    /// Updates the z feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_z Z.
    TORCHFEA_API torchfea_status torchfea_function_Wedge_set_z(const torchfea_handle_wedge *p_object, double p_z);
    /// Returns the dx feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Wedge_get_dx(const torchfea_handle_wedge *p_object, double *p_out_value);
    /// Updates the dx feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_dx Dx.
    TORCHFEA_API torchfea_status torchfea_function_Wedge_set_dx(const torchfea_handle_wedge *p_object, double p_dx);
    /// Returns the dy feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Wedge_get_dy(const torchfea_handle_wedge *p_object, double *p_out_value);
    /// Updates the dy feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_dy Dy.
    TORCHFEA_API torchfea_status torchfea_function_Wedge_set_dy(const torchfea_handle_wedge *p_object, double p_dy);
    /// Returns the dz feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Wedge_get_dz(const torchfea_handle_wedge *p_object, double *p_out_value);
    /// Updates the dz feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_dz Dz.
    TORCHFEA_API torchfea_status torchfea_function_Wedge_set_dz(const torchfea_handle_wedge *p_object, double p_dz);
    /// Returns the ltx feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Wedge_get_ltx(const torchfea_handle_wedge *p_object, double *p_out_value);
    /// Updates the ltx feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_ltx Ltx.
    TORCHFEA_API torchfea_status torchfea_function_Wedge_set_ltx(const torchfea_handle_wedge *p_object, double p_ltx);
    /// Returns the x feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Cylinder_get_x(const torchfea_handle_cylinder *p_object, double *p_out_value);
    /// Updates the x feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_x X.
    TORCHFEA_API torchfea_status torchfea_function_Cylinder_set_x(const torchfea_handle_cylinder *p_object, double p_x);
    /// Returns the y feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Cylinder_get_y(const torchfea_handle_cylinder *p_object, double *p_out_value);
    /// Updates the y feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_y Y.
    TORCHFEA_API torchfea_status torchfea_function_Cylinder_set_y(const torchfea_handle_cylinder *p_object, double p_y);
    /// Returns the z feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Cylinder_get_z(const torchfea_handle_cylinder *p_object, double *p_out_value);
    /// Updates the z feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_z Z.
    TORCHFEA_API torchfea_status torchfea_function_Cylinder_set_z(const torchfea_handle_cylinder *p_object, double p_z);
    /// Returns the dx feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Cylinder_get_dx(const torchfea_handle_cylinder *p_object, double *p_out_value);
    /// Updates the dx feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_dx Dx.
    TORCHFEA_API torchfea_status torchfea_function_Cylinder_set_dx(const torchfea_handle_cylinder *p_object, double p_dx);
    /// Returns the dy feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Cylinder_get_dy(const torchfea_handle_cylinder *p_object, double *p_out_value);
    /// Updates the dy feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_dy Dy.
    TORCHFEA_API torchfea_status torchfea_function_Cylinder_set_dy(const torchfea_handle_cylinder *p_object, double p_dy);
    /// Returns the dz feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Cylinder_get_dz(const torchfea_handle_cylinder *p_object, double *p_out_value);
    /// Updates the dz feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_dz Dz.
    TORCHFEA_API torchfea_status torchfea_function_Cylinder_set_dz(const torchfea_handle_cylinder *p_object, double p_dz);
    /// Returns the radius feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Cylinder_get_radius(const torchfea_handle_cylinder *p_object, double *p_out_value);
    /// Updates the radius feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_radius Radius.
    TORCHFEA_API torchfea_status torchfea_function_Cylinder_set_radius(const torchfea_handle_cylinder *p_object, double p_radius);
    /// Returns the x feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Sphere_get_x(const torchfea_handle_sphere *p_object, double *p_out_value);
    /// Updates the x feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_x X.
    TORCHFEA_API torchfea_status torchfea_function_Sphere_set_x(const torchfea_handle_sphere *p_object, double p_x);
    /// Returns the y feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Sphere_get_y(const torchfea_handle_sphere *p_object, double *p_out_value);
    /// Updates the y feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_y Y.
    TORCHFEA_API torchfea_status torchfea_function_Sphere_set_y(const torchfea_handle_sphere *p_object, double p_y);
    /// Returns the z feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Sphere_get_z(const torchfea_handle_sphere *p_object, double *p_out_value);
    /// Updates the z feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_z Z.
    TORCHFEA_API torchfea_status torchfea_function_Sphere_set_z(const torchfea_handle_sphere *p_object, double p_z);
    /// Returns the radius feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Sphere_get_radius(const torchfea_handle_sphere *p_object, double *p_out_value);
    /// Updates the radius feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_radius Radius.
    TORCHFEA_API torchfea_status torchfea_function_Sphere_set_radius(const torchfea_handle_sphere *p_object, double p_radius);
    /// Returns the x feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Cone_get_x(const torchfea_handle_cone *p_object, double *p_out_value);
    /// Updates the x feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_x X.
    TORCHFEA_API torchfea_status torchfea_function_Cone_set_x(const torchfea_handle_cone *p_object, double p_x);
    /// Returns the y feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Cone_get_y(const torchfea_handle_cone *p_object, double *p_out_value);
    /// Updates the y feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_y Y.
    TORCHFEA_API torchfea_status torchfea_function_Cone_set_y(const torchfea_handle_cone *p_object, double p_y);
    /// Returns the z feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Cone_get_z(const torchfea_handle_cone *p_object, double *p_out_value);
    /// Updates the z feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_z Z.
    TORCHFEA_API torchfea_status torchfea_function_Cone_set_z(const torchfea_handle_cone *p_object, double p_z);
    /// Returns the dx feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Cone_get_dx(const torchfea_handle_cone *p_object, double *p_out_value);
    /// Updates the dx feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_dx Dx.
    TORCHFEA_API torchfea_status torchfea_function_Cone_set_dx(const torchfea_handle_cone *p_object, double p_dx);
    /// Returns the dy feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Cone_get_dy(const torchfea_handle_cone *p_object, double *p_out_value);
    /// Updates the dy feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_dy Dy.
    TORCHFEA_API torchfea_status torchfea_function_Cone_set_dy(const torchfea_handle_cone *p_object, double p_dy);
    /// Returns the dz feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Cone_get_dz(const torchfea_handle_cone *p_object, double *p_out_value);
    /// Updates the dz feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_dz Dz.
    TORCHFEA_API torchfea_status torchfea_function_Cone_set_dz(const torchfea_handle_cone *p_object, double p_dz);
    /// Returns the radius1 feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Cone_get_radius1(const torchfea_handle_cone *p_object, double *p_out_value);
    /// Updates the radius1 feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_radius1 Radius1.
    TORCHFEA_API torchfea_status torchfea_function_Cone_set_radius1(const torchfea_handle_cone *p_object, double p_radius1);
    /// Returns the radius2 feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Cone_get_radius2(const torchfea_handle_cone *p_object, double *p_out_value);
    /// Updates the radius2 feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_radius2 Radius2.
    TORCHFEA_API torchfea_status torchfea_function_Cone_set_radius2(const torchfea_handle_cone *p_object, double p_radius2);
    /// Returns the x feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Torus_get_x(const torchfea_handle_torus *p_object, double *p_out_value);
    /// Updates the x feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_x X.
    TORCHFEA_API torchfea_status torchfea_function_Torus_set_x(const torchfea_handle_torus *p_object, double p_x);
    /// Returns the y feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Torus_get_y(const torchfea_handle_torus *p_object, double *p_out_value);
    /// Updates the y feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_y Y.
    TORCHFEA_API torchfea_status torchfea_function_Torus_set_y(const torchfea_handle_torus *p_object, double p_y);
    /// Returns the z feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Torus_get_z(const torchfea_handle_torus *p_object, double *p_out_value);
    /// Updates the z feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_z Z.
    TORCHFEA_API torchfea_status torchfea_function_Torus_set_z(const torchfea_handle_torus *p_object, double p_z);
    /// Returns the major_radius feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Torus_get_major_radius(const torchfea_handle_torus *p_object, double *p_out_value);
    /// Updates the major_radius feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_major_radius Major radius.
    TORCHFEA_API torchfea_status torchfea_function_Torus_set_major_radius(const torchfea_handle_torus *p_object, double p_major_radius);
    /// Returns the minor_radius feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Torus_get_minor_radius(const torchfea_handle_torus *p_object, double *p_out_value);
    /// Updates the minor_radius feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_minor_radius Minor radius.
    TORCHFEA_API torchfea_status torchfea_function_Torus_set_minor_radius(const torchfea_handle_torus *p_object, double p_minor_radius);
    /// Returns the filename feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_buffer UTF-8 output buffer, or NULL for a length query.
    /// @param[in] p_capacity Capacity of the output buffer in bytes.
    /// @param[out] p_required Required capacity including the terminator.
    TORCHFEA_API torchfea_status torchfea_function_StepImport_get_filename(const torchfea_handle_step_import *p_object, char *p_buffer, size_t p_capacity, size_t *p_required);
    /// Returns the data feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_buffer UTF-8 output buffer, or NULL for a length query.
    /// @param[in] p_capacity Capacity of the output buffer in bytes.
    /// @param[out] p_required Required capacity including the terminator.
    TORCHFEA_API torchfea_status torchfea_function_StepImport_get_data(const torchfea_handle_step_import *p_object, char *p_buffer, size_t p_capacity, size_t *p_required);
    /// Returns the object_id feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_buffer UTF-8 output buffer, or NULL for a length query.
    /// @param[in] p_capacity Capacity of the output buffer in bytes.
    /// @param[out] p_required Required capacity including the terminator.
    TORCHFEA_API torchfea_status torchfea_function_BooleanOperation_get_object_id(const torchfea_handle_boolean_operation *p_object, char *p_buffer, size_t p_capacity, size_t *p_required);
    /// Returns the tool_id feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_buffer UTF-8 output buffer, or NULL for a length query.
    /// @param[in] p_capacity Capacity of the output buffer in bytes.
    /// @param[out] p_required Required capacity including the terminator.
    TORCHFEA_API torchfea_status torchfea_function_BooleanOperation_get_tool_id(const torchfea_handle_boolean_operation *p_object, char *p_buffer, size_t p_capacity, size_t *p_required);
    /// Returns the input_id feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_buffer UTF-8 output buffer, or NULL for a length query.
    /// @param[in] p_capacity Capacity of the output buffer in bytes.
    /// @param[out] p_required Required capacity including the terminator.
    TORCHFEA_API torchfea_status torchfea_function_TransformOperation_get_input_id(const torchfea_handle_transform_operation *p_object, char *p_buffer, size_t p_capacity, size_t *p_required);
    /// Returns the dx feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Translate_get_dx(const torchfea_handle_translate *p_object, double *p_out_value);
    /// Updates the dx feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_dx Dx.
    TORCHFEA_API torchfea_status torchfea_function_Translate_set_dx(const torchfea_handle_translate *p_object, double p_dx);
    /// Returns the dy feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Translate_get_dy(const torchfea_handle_translate *p_object, double *p_out_value);
    /// Updates the dy feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_dy Dy.
    TORCHFEA_API torchfea_status torchfea_function_Translate_set_dy(const torchfea_handle_translate *p_object, double p_dy);
    /// Returns the dz feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Translate_get_dz(const torchfea_handle_translate *p_object, double *p_out_value);
    /// Updates the dz feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_dz Dz.
    TORCHFEA_API torchfea_status torchfea_function_Translate_set_dz(const torchfea_handle_translate *p_object, double p_dz);
    /// Returns the x feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Rotate_get_x(const torchfea_handle_rotate *p_object, double *p_out_value);
    /// Updates the x feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_x X.
    TORCHFEA_API torchfea_status torchfea_function_Rotate_set_x(const torchfea_handle_rotate *p_object, double p_x);
    /// Returns the y feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Rotate_get_y(const torchfea_handle_rotate *p_object, double *p_out_value);
    /// Updates the y feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_y Y.
    TORCHFEA_API torchfea_status torchfea_function_Rotate_set_y(const torchfea_handle_rotate *p_object, double p_y);
    /// Returns the z feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Rotate_get_z(const torchfea_handle_rotate *p_object, double *p_out_value);
    /// Updates the z feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_z Z.
    TORCHFEA_API torchfea_status torchfea_function_Rotate_set_z(const torchfea_handle_rotate *p_object, double p_z);
    /// Returns the ax feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Rotate_get_ax(const torchfea_handle_rotate *p_object, double *p_out_value);
    /// Updates the ax feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_ax Ax.
    TORCHFEA_API torchfea_status torchfea_function_Rotate_set_ax(const torchfea_handle_rotate *p_object, double p_ax);
    /// Returns the ay feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Rotate_get_ay(const torchfea_handle_rotate *p_object, double *p_out_value);
    /// Updates the ay feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_ay Ay.
    TORCHFEA_API torchfea_status torchfea_function_Rotate_set_ay(const torchfea_handle_rotate *p_object, double p_ay);
    /// Returns the az feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Rotate_get_az(const torchfea_handle_rotate *p_object, double *p_out_value);
    /// Updates the az feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_az Az.
    TORCHFEA_API torchfea_status torchfea_function_Rotate_set_az(const torchfea_handle_rotate *p_object, double p_az);
    /// Returns the angle feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Rotate_get_angle(const torchfea_handle_rotate *p_object, double *p_out_value);
    /// Updates the angle feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_angle Angle.
    TORCHFEA_API torchfea_status torchfea_function_Rotate_set_angle(const torchfea_handle_rotate *p_object, double p_angle);
    /// Returns the x feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Dilate_get_x(const torchfea_handle_dilate *p_object, double *p_out_value);
    /// Updates the x feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_x X.
    TORCHFEA_API torchfea_status torchfea_function_Dilate_set_x(const torchfea_handle_dilate *p_object, double p_x);
    /// Returns the y feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Dilate_get_y(const torchfea_handle_dilate *p_object, double *p_out_value);
    /// Updates the y feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_y Y.
    TORCHFEA_API torchfea_status torchfea_function_Dilate_set_y(const torchfea_handle_dilate *p_object, double p_y);
    /// Returns the z feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Dilate_get_z(const torchfea_handle_dilate *p_object, double *p_out_value);
    /// Updates the z feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_z Z.
    TORCHFEA_API torchfea_status torchfea_function_Dilate_set_z(const torchfea_handle_dilate *p_object, double p_z);
    /// Returns the sx feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Dilate_get_sx(const torchfea_handle_dilate *p_object, double *p_out_value);
    /// Updates the sx feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_sx Sx.
    TORCHFEA_API torchfea_status torchfea_function_Dilate_set_sx(const torchfea_handle_dilate *p_object, double p_sx);
    /// Returns the sy feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Dilate_get_sy(const torchfea_handle_dilate *p_object, double *p_out_value);
    /// Updates the sy feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_sy Sy.
    TORCHFEA_API torchfea_status torchfea_function_Dilate_set_sy(const torchfea_handle_dilate *p_object, double p_sy);
    /// Returns the sz feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Dilate_get_sz(const torchfea_handle_dilate *p_object, double *p_out_value);
    /// Updates the sz feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_sz Sz.
    TORCHFEA_API torchfea_status torchfea_function_Dilate_set_sz(const torchfea_handle_dilate *p_object, double p_sz);
    /// Returns the a feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Mirror_get_a(const torchfea_handle_mirror *p_object, double *p_out_value);
    /// Updates the a feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_a A.
    TORCHFEA_API torchfea_status torchfea_function_Mirror_set_a(const torchfea_handle_mirror *p_object, double p_a);
    /// Returns the b feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Mirror_get_b(const torchfea_handle_mirror *p_object, double *p_out_value);
    /// Updates the b feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_b B.
    TORCHFEA_API torchfea_status torchfea_function_Mirror_set_b(const torchfea_handle_mirror *p_object, double p_b);
    /// Returns the c feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Mirror_get_c(const torchfea_handle_mirror *p_object, double *p_out_value);
    /// Updates the c feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_c C.
    TORCHFEA_API torchfea_status torchfea_function_Mirror_set_c(const torchfea_handle_mirror *p_object, double p_c);
    /// Returns the d feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_Mirror_get_d(const torchfea_handle_mirror *p_object, double *p_out_value);
    /// Updates the d feature parameter.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_d D.
    TORCHFEA_API torchfea_status torchfea_function_Mirror_set_d(const torchfea_handle_mirror *p_object, double p_d);
    /// Returns the CAD set name.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_buffer UTF-8 output buffer, or NULL for a length query.
    /// @param[in] p_capacity Capacity of the output buffer in bytes.
    /// @param[out] p_required Required capacity including the terminator.
    TORCHFEA_API torchfea_status torchfea_function_CADSetDefinition_get_name(const torchfea_handle_cad_set_definition *p_object, char *p_buffer, size_t p_capacity, size_t *p_required);
    /// Returns the CAD set kind.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_buffer UTF-8 output buffer, or NULL for a length query.
    /// @param[in] p_capacity Capacity of the output buffer in bytes.
    /// @param[out] p_required Required capacity including the terminator.
    TORCHFEA_API torchfea_status torchfea_function_CADSetDefinition_get_kind(const torchfea_handle_cad_set_definition *p_object, char *p_buffer, size_t p_capacity, size_t *p_required);
    /// Returns the CAD set selector.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_buffer UTF-8 output buffer, or NULL for a length query.
    /// @param[in] p_capacity Capacity of the output buffer in bytes.
    /// @param[out] p_required Required capacity including the terminator.
    TORCHFEA_API torchfea_status torchfea_function_CADSetDefinition_get_selector(const torchfea_handle_cad_set_definition *p_object, char *p_buffer, size_t p_capacity, size_t *p_required);
    /// Appends a Box feature.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_x X.
    /// @param[in] p_y Y.
    /// @param[in] p_z Z.
    /// @param[in] p_dx Dx.
    /// @param[in] p_dy Dy.
    /// @param[in] p_dz Dz.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_add_box(const torchfea_handle_cad_history *p_object, double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, torchfea_handle_box **p_out_object);
    /// Appends a Wedge feature.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_x X.
    /// @param[in] p_y Y.
    /// @param[in] p_z Z.
    /// @param[in] p_dx Dx.
    /// @param[in] p_dy Dy.
    /// @param[in] p_dz Dz.
    /// @param[in] p_ltx Ltx.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_add_wedge(const torchfea_handle_cad_history *p_object, double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, double p_ltx, torchfea_handle_wedge **p_out_object);
    /// Appends a Cylinder feature.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_x X.
    /// @param[in] p_y Y.
    /// @param[in] p_z Z.
    /// @param[in] p_dx Dx.
    /// @param[in] p_dy Dy.
    /// @param[in] p_dz Dz.
    /// @param[in] p_radius Radius.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_add_cylinder(const torchfea_handle_cad_history *p_object, double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, double p_radius, torchfea_handle_cylinder **p_out_object);
    /// Appends a Sphere feature.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_x X.
    /// @param[in] p_y Y.
    /// @param[in] p_z Z.
    /// @param[in] p_radius Radius.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_add_sphere(const torchfea_handle_cad_history *p_object, double p_x, double p_y, double p_z, double p_radius, torchfea_handle_sphere **p_out_object);
    /// Appends a Cone feature.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_x X.
    /// @param[in] p_y Y.
    /// @param[in] p_z Z.
    /// @param[in] p_dx Dx.
    /// @param[in] p_dy Dy.
    /// @param[in] p_dz Dz.
    /// @param[in] p_radius1 Radius1.
    /// @param[in] p_radius2 Radius2.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_add_cone(const torchfea_handle_cad_history *p_object, double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, double p_radius1, double p_radius2, torchfea_handle_cone **p_out_object);
    /// Appends a Torus feature.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_x X.
    /// @param[in] p_y Y.
    /// @param[in] p_z Z.
    /// @param[in] p_major_radius Major radius.
    /// @param[in] p_minor_radius Minor radius.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_add_torus(const torchfea_handle_cad_history *p_object, double p_x, double p_y, double p_z, double p_major_radius, double p_minor_radius, torchfea_handle_torus **p_out_object);
    /// Appends a Fuse feature.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_object_id Object id.
    /// @param[in] p_tool_id Tool id.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_fuse(const torchfea_handle_cad_history *p_object, const char *p_object_id, const char *p_tool_id, torchfea_handle_fuse **p_out_object);
    /// Appends a Cut feature.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_object_id Object id.
    /// @param[in] p_tool_id Tool id.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_cut(const torchfea_handle_cad_history *p_object, const char *p_object_id, const char *p_tool_id, torchfea_handle_cut **p_out_object);
    /// Appends a Intersect feature.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_object_id Object id.
    /// @param[in] p_tool_id Tool id.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_intersect(const torchfea_handle_cad_history *p_object, const char *p_object_id, const char *p_tool_id, torchfea_handle_intersect **p_out_object);
    /// Appends a Fragment feature.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_object_id Object id.
    /// @param[in] p_tool_id Tool id.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_fragment(const torchfea_handle_cad_history *p_object, const char *p_object_id, const char *p_tool_id, torchfea_handle_fragment **p_out_object);
    /// Appends a Translate feature.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_input_id Input id.
    /// @param[in] p_dx Dx.
    /// @param[in] p_dy Dy.
    /// @param[in] p_dz Dz.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_translate(const torchfea_handle_cad_history *p_object, const char *p_input_id, double p_dx, double p_dy, double p_dz, torchfea_handle_translate **p_out_object);
    /// Appends a Rotate feature.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_input_id Input id.
    /// @param[in] p_x X.
    /// @param[in] p_y Y.
    /// @param[in] p_z Z.
    /// @param[in] p_ax Ax.
    /// @param[in] p_ay Ay.
    /// @param[in] p_az Az.
    /// @param[in] p_angle Angle.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_rotate(const torchfea_handle_cad_history *p_object, const char *p_input_id, double p_x, double p_y, double p_z, double p_ax, double p_ay, double p_az, double p_angle, torchfea_handle_rotate **p_out_object);
    /// Appends a Dilate feature.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_input_id Input id.
    /// @param[in] p_x X.
    /// @param[in] p_y Y.
    /// @param[in] p_z Z.
    /// @param[in] p_sx Sx.
    /// @param[in] p_sy Sy.
    /// @param[in] p_sz Sz.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_dilate(const torchfea_handle_cad_history *p_object, const char *p_input_id, double p_x, double p_y, double p_z, double p_sx, double p_sy, double p_sz, torchfea_handle_dilate **p_out_object);
    /// Appends a Mirror feature.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_input_id Input id.
    /// @param[in] p_a A.
    /// @param[in] p_b B.
    /// @param[in] p_c C.
    /// @param[in] p_d D.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_mirror(const torchfea_handle_cad_history *p_object, const char *p_input_id, double p_a, double p_b, double p_c, double p_d, torchfea_handle_mirror **p_out_object);
    /// Embeds a STEP file in the history.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_path Path.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_import_step(const torchfea_handle_cad_history *p_object, const char *p_path, torchfea_handle_step_import **p_out_object);
    /// Writes the final CAD solids as STEP.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_path Path.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_export_step(const torchfea_handle_cad_history *p_object, const char *p_path);
    /// Generates a tetrahedral analysis part.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_mesh_size Mesh size.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_mesh(const torchfea_handle_cad_history *p_object, double p_mesh_size, torchfea_handle_part **p_out_object);
    /// Appends a feature with an explicit identifier.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_operation Operation.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_add(const torchfea_handle_cad_history *p_object, const torchfea_handle_cad_operation *p_operation, torchfea_handle_cad_operation **p_out_object);
    /// Creates or replaces a named topology selection.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_name Name.
    /// @param[in] p_kind Kind.
    /// @param[in] p_selector Selector.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_set_set(const torchfea_handle_cad_history *p_object, const char *p_name, const char *p_kind, const char *p_selector, torchfea_handle_cad_set_definition **p_out_object);
    /// Removes a topology selection.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_name Name.
    /// @param[in] p_kind Kind.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_remove_set(const torchfea_handle_cad_history *p_object, const char *p_name, const char *p_kind);
    /// Returns the operation at a zero-based history index.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_index Index.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_operation_at(const torchfea_handle_cad_history *p_object, size_t p_index, torchfea_handle_cad_operation **p_out_object);
    /// Returns the number of features.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_value Out value.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_get_operation_count(const torchfea_handle_cad_history *p_object, size_t *p_out_value);
    /// Returns the face-wise OCC display triangulation as JSON.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_buffer UTF-8 output buffer, or NULL for a length query.
    /// @param[in] p_capacity Capacity of the output buffer in bytes.
    /// @param[out] p_required Required capacity including the terminator.
    TORCHFEA_API torchfea_status torchfea_function_CADHistory_preview_json(const torchfea_handle_cad_history *p_object, char *p_buffer, size_t p_capacity, size_t *p_required);
    /// Accesses the named CAD history.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_name Name.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADModel_add_part(const torchfea_handle_cad_model *p_object, const char *p_name, torchfea_handle_cad_history **p_out_object);
    /// Accesses the named CAD history.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_name Name.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADModel_get_part(const torchfea_handle_cad_model *p_object, const char *p_name, torchfea_handle_cad_history **p_out_object);
    /// Accesses the named CAD history.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_name Name.
    TORCHFEA_API torchfea_status torchfea_function_CADModel_delete_part(const torchfea_handle_cad_model *p_object, const char *p_name);
    /// Replaces a named CAD history.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_name Name.
    /// @param[in] p_history History.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADModel_set_part(const torchfea_handle_cad_model *p_object, const char *p_name, const torchfea_handle_cad_history *p_history, torchfea_handle_cad_history **p_out_object);
    /// Generates a tetrahedral analysis part.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[in] p_name Name.
    /// @param[in] p_mesh_size Mesh size.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_CADModel_mesh_part(const torchfea_handle_cad_model *p_object, const char *p_name, double p_mesh_size, torchfea_handle_part **p_out_object);
    /// Returns the controller CAD model.
    /// @param[in] p_object Borrowed CAD or controller handle.
    /// @param[out] p_out_object New retained handle on success.
    TORCHFEA_API torchfea_status torchfea_function_FEAController_get_cad(const torchfea_handle_fea_controller *p_object, torchfea_handle_cad_model **p_out_object);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // TORCHFEA_H
