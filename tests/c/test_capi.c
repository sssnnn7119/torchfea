#include "torchfea.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(expr))                                                                                                   \
        {                                                                                                              \
            fprintf(stderr, "Line %d, %s failed. %s\n", __LINE__, #expr, torchfea_function_Error_get_last_error());    \
            exit(EXIT_FAILURE);                                                                                        \
        }                                                                                                              \
    } while (0)
#define OK(call) CHECK((call) == TORCHFEA_OK)

#ifdef TORCHFEA_ENABLE_SENSITIVITY
static torchfea_status set_nodes(torchfea_handle_assembly_definition *p_definition,
                                 const torchfea_handle_tensor *p_nodes, void *p_context)
{
    (void)p_context;
    return torchfea_function_AssemblyDefinition_set_part_parameters(p_definition, "P", p_nodes);
}

static torchfea_status rotation(const torchfea_handle_static_sensitivity_state *const *p_states, size_t p_count,
                                void *p_context, torchfea_handle_tensor **p_out)
{
    const torchfea_handle_assembly *assembly;
    torchfea_handle_tensor *gc, *rgc;
    int64_t start, end;
    (void)p_context;
    CHECK(p_count == 1 || p_count == 2);
    OK(torchfea_function_StaticSensitivityState_apply(p_states[0], &assembly));
    const torchfea_handle_part *part;
    const torchfea_handle_element_3d *solid;
    torchfea_handle_tensor *weights;
    OK(torchfea_function_Assembly_get_part(assembly, "P", &part));
    OK(torchfea_function_Part_get_element(part, "C3D4", &solid));
    OK(torchfea_function_Element3D_get_weights(solid, &weights));
    torchfea_destroy_Tensor(weights);
    OK(torchfea_function_StaticSensitivityState_get_gc(p_states[0], &gc));
    OK(torchfea_function_Assembly_gc_to_rgc(assembly, gc, &rgc));
    OK(torchfea_function_Assembly_get_rgc_slice(assembly, "rp", &start, &end));
    CHECK(end - start == 6);
    if (p_count == 1)
    {
        OK(torchfea_function_Tensor_select(rgc, 0, start + 4, p_out));
    }
    else
    {
        /* The one independent coordinate is the same rotation in both steps. */
        torchfea_handle_tensor *hold, *total;
        OK(torchfea_function_StaticSensitivityState_get_gc(p_states[1], &hold));
        OK(torchfea_function_Tensor_add(gc, hold, &total));
        OK(torchfea_function_Tensor_sum(total, p_out));
        torchfea_destroy_Tensor(total);
        torchfea_destroy_Tensor(hold);
    }
    torchfea_destroy_Tensor(rgc);
    torchfea_destroy_Tensor(gc);
    return TORCHFEA_OK;
}

static torchfea_status squared_jacobian(const torchfea_handle_static_sensitivity_state *const *p_states, size_t p_count,
                                        void *p_context, torchfea_handle_tensor **p_out)
{
    torchfea_handle_tensor *jacobian, *square;
    CHECK(p_count == 1);
    OK(torchfea_function_StaticSensitivityState_get_jacobian(p_states[0], *(const char **)p_context, &jacobian));
    OK(torchfea_function_Tensor_square(jacobian, &square));
    OK(torchfea_function_Tensor_sum(square, p_out));
    torchfea_destroy_Tensor(square);
    torchfea_destroy_Tensor(jacobian);
    return TORCHFEA_OK;
}

static torchfea_status reject_design(torchfea_handle_assembly_definition *p_definition,
                                     const torchfea_handle_tensor *p_nodes, void *p_context)
{
    (void)p_nodes;
    (void)p_context;
    return torchfea_function_AssemblyDefinition_set_part_parameters(p_definition, "unknown_part", p_nodes);
}
#endif

static torchfea_handle_tensor *scalar(double p_value)
{
    torchfea_handle_tensor *value;
    OK(torchfea_create_Tensor(&p_value, 1, NULL, 0, &value));
    return value;
}

/* Read the convergence flag while the result is alive. */
static int step_converged(torchfea_handle_static_implicit_solver *p_solver, const char *p_name)
{
    torchfea_handle_static_result *result;
    torchfea_result_info info;
    OK(torchfea_function_StaticImplicitSolver_get_result(p_solver, p_name, &result));
    OK(torchfea_function_StaticResult_get_info(result, &info));
    torchfea_destroy_StaticResult(result);
    return info.m_converged;
}

/* Build the same one-element problem without going through INP. */
static void test_definition_tree(const char *p_device, double p_expected)
{
    const double coords[] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
    const int64_t shape[] = {4, 3}, connectivity[] = {0, 1, 2, 3}, rows_local[] = {0};
    torchfea_handle_tensor *nodes, *mu = scalar(.45), *kappa = scalar(2. / .444444);
    torchfea_handle_material_definition *material;
    torchfea_handle_element_definition *block;
    torchfea_handle_part_definition *part;
    OK(torchfea_create_Tensor(coords, 12, shape, 2, &nodes));
    OK(torchfea_create_NeoHookeanDefinition(mu, kappa, &material));
    torchfea_destroy_Tensor(mu);
    torchfea_destroy_Tensor(kappa);
    CHECK(torchfea_create_C3D4Definition(connectivity, 3, material, &block) == TORCHFEA_INVALID_ARGUMENT);
    CHECK(!block);
    OK(torchfea_create_C3D4Definition(connectivity, 4, NULL, &block));
    OK(torchfea_function_ElementDefinition_add_material(block, material, "rubber", 0, NULL, 0));
    torchfea_destroy_MaterialDefinition(material);
    OK(torchfea_create_PartDefinition(nodes, 1, &part));
    torchfea_destroy_Tensor(nodes);
    OK(torchfea_function_PartDefinition_set_element(part, "C3D4", block));
    torchfea_destroy_ElementDefinition(block);
    OK(torchfea_function_PartDefinition_set_node_set(part, "base", connectivity, 3));
    OK(torchfea_function_PartDefinition_set_node_set(part, "tip", connectivity + 3, 1));
    torchfea_handle_surface_definition *surface;
    OK(torchfea_create_SurfaceDefinition(&surface));
    OK(torchfea_function_SurfaceDefinition_add_group(surface, "C3D4", rows_local, 1, 2));
    OK(torchfea_function_PartDefinition_set_surface(part, "face", surface));
    torchfea_destroy_SurfaceDefinition(surface);

    torchfea_handle_assembly_definition *model;
    torchfea_handle_instance_definition *instance;
    torchfea_handle_reference_point_definition *point;
    torchfea_handle_constraint_definition *couple;
    torchfea_handle_boundary_definition *boundary;
    torchfea_handle_load_definition *load;
    OK(torchfea_create_AssemblyDefinition(&model));
    OK(torchfea_function_AssemblyDefinition_set_part(model, "P", part));
    OK(torchfea_function_PartDefinition_set_order(part, 2));
    torchfea_destroy_PartDefinition(part);
    OK(torchfea_create_InstanceDefinition("P", NULL, NULL, &instance));
    OK(torchfea_function_AssemblyDefinition_set_instance(model, "ins", instance));
    torchfea_destroy_InstanceDefinition(instance);
    const double center[] = {1, 0, 1};
    OK(torchfea_create_Tensor(center, 3, shape + 1, 1, &nodes));
    OK(torchfea_create_ReferencePointDefinition(nodes, &point));
    torchfea_destroy_Tensor(nodes);
    OK(torchfea_function_AssemblyDefinition_set_reference_point(model, "rp", point));
    torchfea_destroy_ReferencePointDefinition(point);
    OK(torchfea_create_CoupleDefinition("ins", "tip", "rp", &couple));
    OK(torchfea_function_AssemblyDefinition_set_constraint(model, "rigid", couple));
    torchfea_destroy_ConstraintDefinition(couple);
    const int64_t fixed[] = {0, 1, 2, 3, 5};
    OK(torchfea_create_BoundaryConditionDefinition("ins", "base", fixed, 3, &boundary));
    OK(torchfea_function_AssemblyDefinition_set_boundary(model, "base", boundary));
    torchfea_destroy_BoundaryDefinition(boundary);
    OK(torchfea_create_BoundaryConditionRpDefinition("rp", fixed, 5, &boundary));
    OK(torchfea_function_AssemblyDefinition_set_boundary(model, "support", boundary));
    torchfea_destroy_BoundaryDefinition(boundary);
    OK(torchfea_create_PressureDefinition("ins", "face", &load));
    OK(torchfea_function_AssemblyDefinition_set_load(model, "p", load));
    torchfea_destroy_LoadDefinition(load);

    torchfea_static_options options;
    OK(torchfea_function_StaticOptions_get_defaults(&options));
    options.m_tolerance = 1e-12;
    options.m_worker_devices = &p_device;
    options.m_worker_count = 1;
    torchfea_handle_fea_controller *controller;
    OK(torchfea_create_FEAController(model, &options, &controller));
    torchfea_destroy_AssemblyDefinition(model);
    const torchfea_handle_assembly_definition *definition;
    OK(torchfea_function_FEAController_get_definition(controller, &definition));
    OK(torchfea_function_AssemblyDefinition_clone(definition, &model));
    OK(torchfea_function_AssemblyDefinition_get_part(model, "P", &part));
    torchfea_destroy_AssemblyDefinition(model);
    uint8_t order;
    OK(torchfea_function_PartDefinition_get_order(part, &order));
    CHECK(order == 1);
    OK(torchfea_function_PartDefinition_get_element(part, "C3D4", &block));
    torchfea_handle_tensor *surface_rows;
    int64_t face, label;
    OK(torchfea_function_PartDefinition_get_surface(part, "face", &surface));
    OK(torchfea_function_SurfaceDefinition_get_face(surface, 0, &face));
    OK(torchfea_function_SurfaceDefinition_get_indices(surface, 0, &surface_rows));
    torchfea_destroy_SurfaceDefinition(surface);
    OK(torchfea_function_Tensor_copy_indices_to_cpu(surface_rows, &label, 1));
    CHECK(face == 2 && label == 0);
    torchfea_destroy_Tensor(surface_rows);
    torchfea_destroy_PartDefinition(part);
    const char *type;
    OK(torchfea_function_ElementDefinition_get_type(block, &type));
    CHECK(strcmp(type, "C3D4") == 0);
    OK(torchfea_function_ElementDefinition_get_material(block, "rubber", &material));
    OK(torchfea_function_MaterialDefinition_get_type(material, &type));
    CHECK(strcmp(type, "NeoHookean") == 0);
    torchfea_destroy_MaterialDefinition(material);
    torchfea_handle_tensor *rows;
    OK(torchfea_function_ElementDefinition_get_connectivity(block, &rows));
    torchfea_destroy_ElementDefinition(block);
    int64_t indices[4];
    OK(torchfea_function_Tensor_copy_indices_to_cpu(rows, indices, 4));
    CHECK(memcmp(indices, connectivity, sizeof(indices)) == 0);
    torchfea_destroy_Tensor(rows);

    torchfea_handle_static_implicit_solver *solver;
    torchfea_handle_work_condition *step;
    torchfea_handle_load_parameters *parameters;
    torchfea_handle_tensor *pressure = scalar(.01);
    OK(torchfea_function_FEAController_get_solver(controller, &solver));
    OK(torchfea_create_WorkCondition("pressure", &step));
    OK(torchfea_create_PressureParameters(pressure, &parameters));
    OK(torchfea_function_WorkCondition_set_load_parameters(step, "p", parameters));
    OK(torchfea_function_StaticImplicitSolver_add_step(solver, step, NULL));
    torchfea_destroy_LoadParameters(parameters);
    torchfea_destroy_Tensor(pressure);
    OK(torchfea_function_FEAController_initialize(controller));
    torchfea_handle_assembly *assembly;
    OK(torchfea_function_FEAController_get_assembly(controller, &assembly));
    uint64_t independent_count;
    OK(torchfea_function_Assembly_get_num_gc_dofs(assembly, &independent_count));
    CHECK(independent_count == 1);

    const torchfea_handle_part *mesh;
    const torchfea_handle_element_3d *solid;
    const torchfea_handle_materials_base *law;
    OK(torchfea_function_Assembly_get_part(assembly, "P", &mesh));
    OK(torchfea_function_Part_get_element(mesh, "C3D4", &solid));
    OK(torchfea_function_Element3D_get_material(solid, "rubber", &law));
    CHECK(torchfea_function_NeoHookean_get_parameters(law, &mu, &mu) != TORCHFEA_OK);
    CHECK(mu == NULL);
    OK(torchfea_function_NeoHookean_get_parameters(law, &mu, &kappa));
    double shear, bulk;
    OK(torchfea_function_Tensor_copy_to_cpu(mu, &shear, 1));
    OK(torchfea_function_Tensor_copy_to_cpu(kappa, &bulk, 1));
    CHECK(shear == .45 && bulk == 2. / .444444);
    torchfea_destroy_Tensor(mu);
    torchfea_destroy_Tensor(kappa);

    OK(torchfea_function_FEAController_solve(controller));
    torchfea_handle_static_result *result;
    torchfea_handle_tensor *equilibrium;
    double angle;
    OK(torchfea_function_StaticImplicitSolver_get_result(solver, "pressure", &result));
    OK(torchfea_function_StaticResult_get_gc(result, &equilibrium));
    OK(torchfea_function_Tensor_copy_to_cpu(equilibrium, &angle, 1));
    CHECK(fabs(angle - p_expected) < 1e-11);
    torchfea_destroy_StaticResult(result);

    torchfea_handle_system *system;
    torchfea_handle_tensor *gc, *force, *coo, *values, *solution;
    torchfea_handle_sparse_solver *linear;
    OK(torchfea_function_Assembly_prepare(assembly));
    OK(torchfea_function_Assembly_prepare(assembly));
    OK(torchfea_function_Assembly_apply(assembly, NULL, step, 1.));
    OK(torchfea_function_Assembly_get_initial_gc(assembly, &gc));
    OK(torchfea_function_Assembly_assemble_gc_system(assembly, gc, &system));
    OK(torchfea_function_System_get_force(system, &force));
    OK(torchfea_function_System_get_indices(system, &coo));
    OK(torchfea_function_System_get_values(system, &values));
    torchfea_destroy_System(system);
    torchfea_destroy_Tensor(gc);
    OK(torchfea_function_SparseSolver_from_coo(coo, values, 1, NULL, &linear));
    torchfea_destroy_Tensor(coo);
    torchfea_destroy_Tensor(values);
    OK(torchfea_function_SparseSolver_factorize(linear));
    OK(torchfea_function_SparseSolver_solve(linear, force, NULL, 1e-8, 100, &solution));
    torchfea_destroy_SparseSolver(linear);
    torchfea_destroy_Tensor(force);
    OK(torchfea_function_Tensor_copy_to_cpu(solution, &angle, 1));
    CHECK(isfinite(angle) && fabs(angle) > 1e-5);
    torchfea_destroy_Tensor(solution);
    OK(torchfea_function_Assembly_get_initial_gc(assembly, &gc));
    OK(torchfea_function_Tensor_copy_to_cpu(gc, &angle, 1));
    CHECK(angle == 0.);
    torchfea_destroy_Tensor(gc);

    /* With one Newton evaluation, only roots starting at equilibrium converge. */
    options.m_maximum_iteration = 0;
    options.m_maximum_cutbacks = 0;
    OK(torchfea_function_FEAController_set_solver(controller, &options));
    OK(torchfea_function_FEAController_get_solver(controller, &solver));
    OK(torchfea_function_StaticImplicitSolver_add_step(solver, step, NULL));
    OK(torchfea_function_WorkCondition_get_load_parameters(step, "p", &parameters));
    torchfea_destroy_WorkCondition(step);
    OK(torchfea_create_WorkCondition("repeat", &step));
    OK(torchfea_function_WorkCondition_set_load_parameters(step, "p", parameters));
    torchfea_destroy_LoadParameters(parameters);
    OK(torchfea_function_StaticImplicitSolver_add_step(solver, step, NULL));
    torchfea_destroy_WorkCondition(step);

    const torchfea_handle_tensor *guesses[] = {equilibrium, equilibrium};
    const char *roots[] = {"pressure", "pressure"};
    CHECK(torchfea_function_StaticImplicitSolver_set_initial_guess(solver, roots, guesses, 2) ==
          TORCHFEA_INVALID_ARGUMENT);
    CHECK(torchfea_function_StaticImplicitSolver_set_initial_guess(solver, NULL, guesses, 1) ==
          TORCHFEA_INVALID_ARGUMENT);
    roots[1] = "repeat";
    OK(torchfea_function_StaticImplicitSolver_set_initial_guess(solver, roots, guesses, 2));
    OK(torchfea_function_FEAController_solve(controller));
    CHECK(step_converged(solver, "pressure") && step_converged(solver, "repeat"));

    /* Replacing the map leaves the omitted root at zero. */
    OK(torchfea_function_StaticImplicitSolver_set_initial_guess(solver, roots, guesses, 1));
    torchfea_destroy_Tensor(equilibrium);
    OK(torchfea_function_FEAController_solve(controller));
    CHECK(step_converged(solver, "pressure") && !step_converged(solver, "repeat"));

    /* Clearing the settings restores a zero start for every root. */
    OK(torchfea_function_StaticImplicitSolver_set_initial_guess(solver, NULL, NULL, 0));
    OK(torchfea_function_FEAController_solve(controller));
    OK(torchfea_function_StaticImplicitSolver_get_result(solver, "pressure", &result));
    torchfea_result_info info;
    OK(torchfea_function_StaticResult_get_info(result, &info));
    CHECK(!info.m_converged && !info.m_has_gc);
    CHECK(torchfea_function_StaticResult_get_gc(result, &gc) == TORCHFEA_INVALID_ARGUMENT);
    CHECK(gc == NULL);
    OK(torchfea_function_StaticResult_save(result, "stopped.tres"));
    CHECK(fopen("stopped.tres", "rb") == NULL);
    torchfea_destroy_StaticResult(result);
    torchfea_destroy_FEAController(controller);
}

static torchfea_handle_fea_controller *make_controller(double p_height, const char *p_device)
{
    FILE *file = fopen("pressure.inp", "wb");
    CHECK(file);
    CHECK(fprintf(file,
                  "*Part,name=P\n*Node\n1,0,0,0\n2,1,0,0\n3,0,1,0\n4,0,0,%.17g\n"
                  "*Element,type=C3D4,elset=solid\n10,1,2,3,4\n*Nset,nset=base,generate\n1,3,1\n"
                  "*Nset,nset=tip\n4\n*Surface,type=ELEMENT,name=face\nsolid,S3\n"
                  "*Solid Section,elset=solid,material=Rubber\n,\n*End Part\n"
                  "*Material,name=Rubber\n*Hyperelastic,neo hooke\n.225,.444444\n"
                  "*Assembly,name=A\n*Instance,name=ins,part=P\n*End Instance\n"
                  "*Node\n1,1,0,1\n*Nset,nset=rp\n1\n*Surface,type=NODE,name=head\nins.tip,1.\n"
                  "*Coupling,constraint name=rigid,ref node=rp,surface=head\n*Kinematic\n1,3\n*End Assembly\n"
                  "*Boundary\nins.base,1,3\nrp,1,4\nrp,6,6\n"
                  "*Step,name=pressure,nlgeom=YES,inc=2\n*Static\n.5,1,1e-6,.5\n"
                  "*Dsload\nins.face,P,.01\n*End Step\n",
                  p_height) > 0);
    CHECK(fclose(file) == 0);

    torchfea_handle_fea_inp *inp;
    torchfea_handle_fea_controller *controller;
    torchfea_static_options options;
    OK(torchfea_function_FeaInp_from_inp("pressure.inp", &inp));
    torchfea_handle_part_definition *imported_part;
    CHECK(torchfea_function_FeaInp_to_part(inp, "missing", &imported_part) == TORCHFEA_OUT_OF_RANGE);
    CHECK(imported_part == NULL);
    OK(torchfea_function_FeaInp_to_part(inp, "P", &imported_part));
    OK(torchfea_function_FeaInp_to_controller(inp, 1, &controller));
    torchfea_destroy_FeaInp(inp);
    int64_t imported_face;
    torchfea_handle_surface_definition *surface;
    OK(torchfea_function_PartDefinition_get_surface(imported_part, "face", &surface));
    OK(torchfea_function_SurfaceDefinition_get_face(surface, 0, &imported_face));
    torchfea_destroy_SurfaceDefinition(surface);
    CHECK(imported_face == 2);
    torchfea_destroy_PartDefinition(imported_part);
    OK(torchfea_function_StaticOptions_get_defaults(&options));
    options.m_tolerance = 1e-12;
    options.m_worker_devices = &p_device;
    options.m_worker_count = 1;
    OK(torchfea_function_FEAController_set_solver(controller, &options));

    const torchfea_handle_assembly_definition *definition;
    const char *load;
    size_t count;
    OK(torchfea_function_FEAController_get_definition(controller, &definition));
    OK(torchfea_function_AssemblyDefinition_get_load_count(definition, &count));
    CHECK(count == 1);
    OK(torchfea_function_AssemblyDefinition_get_load_name(definition, 0, &load));

    torchfea_handle_static_implicit_solver *solver;
    torchfea_handle_work_condition *step;
    torchfea_handle_load_parameters *parameters;
    torchfea_handle_tensor *scalar;
    const double pressure = .01;
    OK(torchfea_function_FEAController_get_solver(controller, &solver));
    OK(torchfea_create_WorkCondition("pressure", &step));
    OK(torchfea_create_Tensor(&pressure, 1, NULL, 0, &scalar));
    OK(torchfea_create_PressureParameters(scalar, &parameters));
    torchfea_destroy_Tensor(scalar);
    OK(torchfea_function_WorkCondition_set_load_parameters(step, load, parameters));
    OK(torchfea_function_StaticImplicitSolver_add_step(solver, step, NULL));
    torchfea_destroy_WorkCondition(step);
    OK(torchfea_create_WorkCondition("hold", &step));
    OK(torchfea_function_WorkCondition_set_load_parameters(step, load, parameters));
    torchfea_destroy_LoadParameters(parameters);
    OK(torchfea_function_StaticImplicitSolver_add_step(solver, step, "pressure"));
    torchfea_destroy_WorkCondition(step);
    return controller;
}

static void evaluate(double p_height, const char *p_device, double p_values[2], double *p_gradients)
{
    torchfea_handle_fea_controller *controller = make_controller(p_height, p_device);
    torchfea_handle_assembly *assembly;
    torchfea_handle_static_implicit_solver *solver;
    if (p_gradients)
    {
        OK(torchfea_function_FEAController_initialize(controller));
        OK(torchfea_function_FEAController_get_assembly(controller, &assembly));
        OK(torchfea_function_FEAController_save_model(controller, "model.tfea"));
        torchfea_destroy_FEAController(controller);
        OK(torchfea_function_FEAController_load_model("model.tfea", &p_device, 1, &controller));
    }
    OK(torchfea_function_FEAController_get_solver(controller, &solver));
    if (p_gradients)
    {
        size_t count;
        const char *parent;
        OK(torchfea_function_StaticImplicitSolver_get_step_count(solver, &count));
        CHECK(count == 2);
        OK(torchfea_function_StaticImplicitSolver_get_parent(solver, "hold", &parent));
        CHECK(parent && strcmp(parent, "pressure") == 0);
    }
    OK(torchfea_function_FEAController_solve(controller));
    torchfea_handle_static_result *result;
    torchfea_result_info info;
    OK(torchfea_function_StaticImplicitSolver_get_result(solver, "pressure", &result));
    OK(torchfea_function_StaticResult_get_info(result, &info));
    CHECK(info.m_converged && info.m_has_gc);
    CHECK(strcmp(info.m_name, "pressure") == 0 && strcmp(info.m_execution_device, p_device) == 0);

    const torchfea_handle_assembly_definition *definition;
    torchfea_handle_static_sensitivity_analyzer *analyzer;
    const char *step = "pressure", *load;
    torchfea_handle_tensor *jacobian;
    double jac;
    OK(torchfea_function_FEAController_get_definition(controller, &definition));
    OK(torchfea_function_AssemblyDefinition_get_load_name(definition, 0, &load));
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    OK(torchfea_create_StaticSensitivityAnalyzer(definition, &analyzer));
    OK(torchfea_function_StaticSensitivityAnalyzer_add_result(analyzer, result));
    torchfea_handle_static_result *hold;
    OK(torchfea_function_StaticImplicitSolver_get_result(solver, "hold", &hold));
    OK(torchfea_function_StaticSensitivityAnalyzer_add_result(analyzer, hold));
    torchfea_destroy_StaticResult(hold);
    OK(torchfea_function_StaticSensitivityAnalyzer_get_jacobian(analyzer, step, load, &jacobian));
    OK(torchfea_function_Tensor_copy_to_cpu(jacobian, &jac, 1));
    torchfea_destroy_Tensor(jacobian);
    p_values[1] = jac * jac;

    if (p_gradients)
    {
        const char *steps[] = {step, "hold"};
        const char *backend;
        torchfea_handle_jacobian *blocks;
        double value;
        OK(torchfea_function_StaticImplicitSolver_get_linear_solver_backend(solver, &backend));
        CHECK(strcmp(backend, "not_run") != 0);
        OK(torchfea_function_StaticSensitivityAnalyzer_get_jacobians(analyzer, steps, 2, &load, 1, &blocks));
        OK(torchfea_function_Jacobian_get_block(blocks, "hold", load, &jacobian));
        torchfea_destroy_Jacobian(blocks);
        OK(torchfea_function_Tensor_copy_to_cpu(jacobian, &value, 1));
        torchfea_destroy_Tensor(jacobian);
        CHECK(fabs(value - jac) < 1e-10);

        uint64_t count;
        const torchfea_handle_part *part;
        torchfea_handle_tensor *nodes, *gradient;
        const int64_t *shape;
        size_t rank;
        double data[12];
        OK(torchfea_function_FEAController_get_assembly(controller, &assembly));
        OK(torchfea_function_Assembly_get_part(assembly, "P", &part));
        OK(torchfea_function_Part_get_nodes(part, &nodes));
        OK(torchfea_function_Tensor_get_shape(nodes, &shape, &rank));
        CHECK(rank == 2 && shape[0] == 4 && shape[1] == 3);
        CHECK(torchfea_function_Tensor_copy_to_cpu(nodes, data, 11) == TORCHFEA_INVALID_ARGUMENT);
        CHECK(torchfea_function_StaticSensitivityAnalyzer_get_sensitivity(
                  analyzer, &step, 1, nodes, reject_design, rotation, NULL, &gradient) == TORCHFEA_CALLBACK_ERROR);
        CHECK(!gradient && *torchfea_function_Error_get_last_error());
        OK(torchfea_function_StaticSensitivityAnalyzer_get_sensitivity(analyzer, &step, 1, nodes, set_nodes, rotation,
                                                                       NULL, &gradient));
        OK(torchfea_function_Tensor_copy_to_cpu(gradient, data, 12));
        p_gradients[0] = data[11];
        torchfea_destroy_Tensor(gradient);
        OK(torchfea_function_StaticSensitivityAnalyzer_get_sensitivity(analyzer, steps, 2, nodes, set_nodes, rotation,
                                                                       NULL, &gradient));
        OK(torchfea_function_Tensor_copy_to_cpu(gradient, data, 12));
        CHECK(fabs(data[11] - 2. * p_gradients[0]) < 1e-9);
        torchfea_destroy_Tensor(gradient);
        OK(torchfea_function_StaticSensitivityAnalyzer_get_jacobian_sensitivity(
            analyzer, &step, 1, &load, 1, nodes, set_nodes, squared_jacobian, &load, &gradient));
        OK(torchfea_function_Tensor_copy_to_cpu(gradient, data, 12));
        p_gradients[1] = data[11];
        torchfea_destroy_Tensor(gradient);
        torchfea_destroy_Tensor(nodes);

        /* Replay the step on a fresh assembly without relying on the solver's last applied load. */
        torchfea_handle_work_condition *target;
        torchfea_handle_tensor *displacement, *force;
        double residual;
        OK(torchfea_function_StaticResult_get_work_condition(result, &target));
        OK(torchfea_function_StaticResult_get_gc(result, &displacement));
        OK(torchfea_function_Assembly_prepare(assembly));
        OK(torchfea_function_Assembly_get_num_gc_dofs(assembly, &count));
        CHECK(count == 1);
        OK(torchfea_function_Assembly_get_num_rgc_dofs(assembly, &count));
        CHECK(count == 18);
        OK(torchfea_function_Assembly_apply(assembly, NULL, target, 1.));
        torchfea_destroy_WorkCondition(target);
        OK(torchfea_function_Assembly_assemble_gc_force(assembly, displacement, &force));
        OK(torchfea_function_Tensor_copy_to_cpu(force, &residual, 1));
        CHECK(fabs(residual) < 1e-10);
        torchfea_destroy_Tensor(force);
        torchfea_destroy_Tensor(displacement);
    }

    torchfea_destroy_StaticSensitivityAnalyzer(analyzer);
#else
    CHECK(torchfea_create_StaticSensitivityAnalyzer(definition, &analyzer) == TORCHFEA_RUNTIME_ERROR);
    CHECK(!analyzer && strstr(torchfea_function_Error_get_last_error(), "TORCHFEA_ENABLE_SENSITIVITY=ON"));
#endif
    torchfea_destroy_FEAController(controller);
    if (p_gradients)
    {
        OK(torchfea_function_StaticResult_save(result, "result.tres"));
        torchfea_destroy_StaticResult(result);
        OK(torchfea_function_StaticResult_load("result.tres", &result));
    }
    torchfea_handle_tensor *gc;
    OK(torchfea_function_StaticResult_get_gc(result, &gc));
    torchfea_destroy_StaticResult(result);
    OK(torchfea_function_Tensor_copy_to_cpu(gc, p_values, 1));
    torchfea_destroy_Tensor(gc);
}

int main(int argc, char **argv)
{
    const char *device = argc > 1 ? argv[1] : "cpu";
    torchfea_handle_tensor *invalid;
    CHECK(torchfea_create_Tensor(NULL, 1, NULL, 0, &invalid) == TORCHFEA_INVALID_ARGUMENT);
    CHECK(!invalid && *torchfea_function_Error_get_last_error());
    torchfea_destroy_Tensor(NULL);

    const double h = 1e-5;
    double values[2], plus[2], minus[2], gradients[2];
    evaluate(1., device, values, gradients);
    test_definition_tree(device, values[0]);
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    evaluate(1. + h, device, plus, NULL);
    evaluate(1. - h, device, minus, NULL);
    for (size_t i = 0; i < 2; ++i)
    {
        const double fd = (plus[i] - minus[i]) / (2. * h);
        printf("%s value %.12g, gradient %.12g, finite difference %.12g\n", i ? "Squared Jacobian" : "Rotation",
               values[i], gradients[i], fd);
        CHECK(fabs(fd) > 1e-7 && fabs(gradients[i] - fd) < 1e-7 + 1e-5 * fabs(fd));
    }
#endif
    return EXIT_SUCCESS;
}
