#include "torchfea.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(p_expression)                                      \
    do                                                           \
    {                                                            \
        const torchfea_status status = (p_expression);           \
        if (status != TORCHFEA_OK)                               \
        {                                                        \
            fprintf(stderr,                                      \
                    "%s:%d: %s: %s\n",                           \
                    __FILE__,                                    \
                    __LINE__,                                    \
                    #p_expression,                               \
                    torchfea_function_Runtime_get_last_error()); \
            exit(EXIT_FAILURE);                                  \
        }                                                        \
    } while (0)

#define REQUIRE(p_expression)                                                  \
    do                                                                         \
    {                                                                          \
        if (!(p_expression))                                                   \
        {                                                                      \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #p_expression); \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

/// Context shared by synchronous C design and objective callbacks.
struct ObjectiveContext
{
    torchfea_handle_mooney_rivlin *m_material;  ///< Material assigned to the tetrahedral block.
    int m_mode;            ///< Zero for displacement, one for Jacobian, two for multistep.
    int m_check_borrowed;  ///< Check borrowed callback lifetime rules once.
};

/// Creates a scalar float64 Tensor in independent storage.
static torchfea_handle_tensor *scalar(const double p_value)
{
    torchfea_handle_tensor *result = NULL;
    CHECK(torchfea_create_tensor(&p_value, sizeof(p_value), NULL, 0, TORCHFEA_FLOAT64, NULL, 0, &result));
    return result;
}

/// Creates the one-entry parameter vector expected by Pressure.
static torchfea_handle_tensor *pressure_parameter(const double p_value)
{
    const int64_t shape[] = {1};
    torchfea_handle_tensor *result = NULL;
    CHECK(torchfea_create_tensor(&p_value, sizeof(p_value), shape, 1, TORCHFEA_FLOAT64, NULL, 0, &result));
    return result;
}

/// Reads a one-element float64 Tensor.
static double number(const torchfea_handle_tensor *p_tensor)
{
    double result = 0.;
    CHECK(torchfea_function_Tensor_copy_data(p_tensor, &result, sizeof(result)));
    return result;
}

/// Stores c10 = design squared, retaining the differentiation leaf's graph.
static torchfea_status apply_design(torchfea_handle_assembly *p_assembly,
                                    const torchfea_handle_tensor *p_design_vars,
                                    void *p_user_data)
{
    struct ObjectiveContext *context = (struct ObjectiveContext *)p_user_data;
    torchfea_handle_tensor *parameter = NULL;
    torchfea_status status;
    if (context->m_check_borrowed)
    {
        torchfea_handle_assembly *retained = NULL;
        REQUIRE(torchfea_destroy_assembly(p_assembly) == TORCHFEA_INVALID_ARGUMENT);
        CHECK(torchfea_function_Serializable_retain(p_assembly, &retained));
        CHECK(torchfea_destroy_serializable(retained));
        context->m_check_borrowed = 0;
    }
    status = torchfea_function_Tensor_pow(p_design_vars, 2., &parameter);
    if (status == TORCHFEA_OK)
    {
        status = torchfea_function_MooneyRivlin_set_c10(context->m_material, parameter);
    }
    if (parameter)
    {
        const torchfea_status release_status = torchfea_destroy_tensor(parameter);
        if (status == TORCHFEA_OK)
        {
            status = release_status;
        }
    }
    return status;
}

/// Evaluates displacement/Jacobian objectives with an explicit material term.
static torchfea_status objective(torchfea_handle_static_result *const *p_results,
                                 size_t p_result_count,
                                 torchfea_handle_assembly *p_assembly,
                                 void *p_user_data,
                                 torchfea_handle_tensor **p_out_objective)
{
    const struct ObjectiveContext *context = (const struct ObjectiveContext *)p_user_data;
    torchfea_handle_tensor *total = scalar(0.);
    size_t result_index;
    (void)p_assembly;
    REQUIRE(p_result_count == (context->m_mode == 2 ? 2u : 1u));
    for (result_index = 0; result_index < p_result_count; ++result_index)
    {
        torchfea_handle_tensor *gc = NULL;
        torchfea_handle_tensor *square = NULL;
        torchfea_handle_tensor *term = NULL;
        torchfea_handle_tensor *next = NULL;
        CHECK(torchfea_function_StaticResult_get_gc(p_results[result_index], &gc));
        CHECK(torchfea_function_Tensor_pow(gc, 2., &square));
        CHECK(torchfea_function_Tensor_sum(square, &term));
        CHECK(torchfea_function_Tensor_add(total, term, &next));
        CHECK(torchfea_destroy_tensor(total));
        total = next;
        CHECK(torchfea_destroy_tensor(term));
        CHECK(torchfea_destroy_tensor(square));
        CHECK(torchfea_destroy_tensor(gc));
        if (context->m_mode)
        {
            torchfea_handle_tensor *jacobian = NULL;
            torchfea_handle_tensor *jacobian_square = NULL;
            torchfea_handle_tensor *jacobian_term = NULL;
            torchfea_handle_tensor *sum = NULL;
            CHECK(
                torchfea_function_StaticResult_get_jacobian(p_results[result_index], "pressure", &jacobian));
            CHECK(torchfea_function_Tensor_pow(jacobian, 2., &jacobian_square));
            CHECK(torchfea_function_Tensor_sum(jacobian_square, &jacobian_term));
            CHECK(torchfea_function_Tensor_add(total, jacobian_term, &sum));
            CHECK(torchfea_destroy_tensor(total));
            total = sum;
            CHECK(torchfea_destroy_tensor(jacobian_term));
            CHECK(torchfea_destroy_tensor(jacobian_square));
            CHECK(torchfea_destroy_tensor(jacobian));
        }
    }
    {
        torchfea_handle_tensor *parameter = NULL;
        torchfea_handle_tensor *sum = NULL;
        torchfea_handle_tensor *coefficient = scalar(.2);
        torchfea_handle_tensor *explicit_term = NULL;
        CHECK(torchfea_function_MooneyRivlin_get_c10(context->m_material, &parameter));
        CHECK(torchfea_function_Tensor_sum(parameter, &sum));
        CHECK(torchfea_function_Tensor_multiply(sum, coefficient, &explicit_term));
        CHECK(torchfea_function_Tensor_add(total, explicit_term, p_out_objective));
        CHECK(torchfea_destroy_tensor(explicit_term));
        CHECK(torchfea_destroy_tensor(coefficient));
        CHECK(torchfea_destroy_tensor(sum));
        CHECK(torchfea_destroy_tensor(parameter));
        CHECK(torchfea_destroy_tensor(total));
    }
    return TORCHFEA_OK;
}

/// Reports a deliberate callback failure after transferring a valid owned objective.
static torchfea_status failing_objective(torchfea_handle_static_result *const *p_results,
                                         size_t p_result_count,
                                         torchfea_handle_assembly *p_assembly,
                                         void *p_user_data,
                                         torchfea_handle_tensor **p_out_objective)
{
    (void)p_results;
    (void)p_result_count;
    (void)p_assembly;
    (void)p_user_data;
    *p_out_objective = scalar(1.);
    return TORCHFEA_INVALID_ARGUMENT;
}

/// Solves every requested work condition at a perturbed design for an independent difference.
static double evaluate(torchfea_handle_fea_controller *p_controller,
                       torchfea_handle_assembly *p_assembly,
                       torchfea_handle_pressure *p_pressure,
                       struct ObjectiveContext *p_context,
                       const double p_design)
{
    torchfea_handle_tensor *design = scalar(p_design);
    torchfea_handle_static_result *states[2] = {NULL, NULL};
    torchfea_handle_tensor *loss = NULL;
    const size_t count = p_context->m_mode == 2 ? 2u : 1u;
    size_t state_index;
    CHECK(apply_design(p_assembly, design, p_context));
    for (state_index = 0; state_index < count; ++state_index)
    {
        torchfea_handle_tensor *pressure = pressure_parameter(state_index ? .03 : .02);
        int converged = 0;
        CHECK(torchfea_function_BaseLoad_set_parameters(p_pressure, pressure));
        CHECK(torchfea_function_FEAController_solve(
            p_controller, NULL, 1, p_context->m_mode != 0, &states[state_index]));
        CHECK(torchfea_function_StaticResult_get_converged(states[state_index], &converged));
        REQUIRE(converged);
        CHECK(torchfea_destroy_tensor(pressure));
    }
    CHECK(objective(states, count, p_assembly, p_context, &loss));
    {
        const double result = number(loss);
        CHECK(torchfea_destroy_tensor(loss));
        CHECK(torchfea_destroy_tensor(design));
        for (state_index = 0; state_index < count; ++state_index)
        {
            CHECK(torchfea_destroy_static_result(states[state_index]));
        }
        return result;
    }
}

int main(int p_argc, char **p_argv)
{
    const double nodes[] = {0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.};
    const int64_t node_shape[] = {4, 3};
    const int64_t cells[] = {0, 1, 2, 3};
    const int64_t cell_shape[] = {1, 4};
    const int64_t label_data[] = {41};
    const int64_t one_shape[] = {1};
    const int64_t base_data[] = {0, 1, 2};
    const int64_t three_shape[] = {3};
    const int64_t tip_data[] = {3};
    const int64_t fixed_dofs[] = {0, 1, 2};
    const int64_t guided_dofs[] = {0, 1};
    const int64_t face[] = {2};
    const char *load_names[] = {"pressure"};
    const double design_value = sqrt(.6);
    torchfea_handle_fea_controller *controller = NULL;
    torchfea_handle_assembly *assembly = NULL;
    torchfea_handle_static_implicit_solver *solver = NULL;
    torchfea_handle_part *part = NULL;
    torchfea_handle_c3d4 *element = NULL;
    torchfea_handle_mooney_rivlin *material = NULL;
    torchfea_handle_instance *instance = NULL;
    torchfea_handle_boundary_condition *boundary = NULL;
    torchfea_handle_boundary_condition *guide = NULL;
    torchfea_handle_pressure *pressure = NULL;
    torchfea_handle_tensor *node_tensor = NULL;
    torchfea_handle_tensor *cell_tensor = NULL;
    torchfea_handle_tensor *labels = NULL;
    torchfea_handle_tensor *base = NULL;
    torchfea_handle_tensor *tip = NULL;
    torchfea_handle_tensor *c10 = scalar(.6);
    torchfea_handle_tensor *c01 = scalar(.1);
    torchfea_handle_tensor *kappa = scalar(4.5);
    torchfea_handle_tensor *design = scalar(design_value);
    torchfea_handle_static_result *states[2] = {NULL, NULL};
    torchfea_options_static options;
    struct ObjectiveContext context;
    int mode;

    REQUIRE(p_argc == 3);
    CHECK(torchfea_function_Runtime_set_default_dtype(TORCHFEA_FLOAT64));
    CHECK(torchfea_function_Runtime_set_num_threads(1));
    CHECK(torchfea_create_fea_controller(&controller));
    CHECK(torchfea_create_assembly(NULL, &assembly));
    CHECK(torchfea_options_static_default(&options));
    options.m_tol_error = 1e-10;
    CHECK(torchfea_create_static_implicit_solver(&options, &solver));
    CHECK(torchfea_function_FEAController_set_assembly(controller, assembly));
    CHECK(torchfea_function_FEAController_set_solver(controller, solver));
    CHECK(
        torchfea_create_tensor(nodes, sizeof(nodes), node_shape, 2, TORCHFEA_FLOAT64, NULL, 0, &node_tensor));
    CHECK(torchfea_create_tensor(cells, sizeof(cells), cell_shape, 2, TORCHFEA_INT64, NULL, 0, &cell_tensor));
    CHECK(torchfea_create_tensor(
        label_data, sizeof(label_data), one_shape, 1, TORCHFEA_INT64, NULL, 0, &labels));
    CHECK(
        torchfea_create_tensor(base_data, sizeof(base_data), three_shape, 1, TORCHFEA_INT64, NULL, 0, &base));
    CHECK(torchfea_create_tensor(tip_data, sizeof(tip_data), one_shape, 1, TORCHFEA_INT64, NULL, 0, &tip));
    CHECK(torchfea_create_part(node_tensor, &part));
    CHECK(torchfea_create_c3d4(labels, cell_tensor, &element));
    CHECK(torchfea_create_mooney_rivlin(c10, c01, kappa, &material));
    CHECK(torchfea_function_BaseElement_set_materials(element, material, "material", NULL));
    CHECK(torchfea_function_Part_add_element(part, element, "tet"));
    CHECK(torchfea_function_Part_add_node_set(part, "base", base));
    CHECK(torchfea_function_Part_add_node_set(part, "tip", tip));
    CHECK(torchfea_function_Part_add_surface_set(
        part, "face", (const torchfea_handle_tensor *const *)&labels, face, 1));
    {
        const torchfea_handle_tensor *exterior_labels[] = {labels, labels, labels, labels};
        const int64_t exterior_faces[] = {0, 1, 2, 3};
        CHECK(torchfea_function_Part_add_surface_set(part, "extern", exterior_labels, exterior_faces, 4));
    }
    CHECK(torchfea_function_Assembly_add_part(assembly, part, "solid"));
    CHECK(torchfea_create_instance("solid", NULL, NULL, &instance));
    CHECK(torchfea_function_Assembly_add_instance(assembly, instance, "instance"));
    CHECK(torchfea_create_boundary_condition("instance", "base", fixed_dofs, 3, &boundary));
    CHECK(torchfea_create_boundary_condition("instance", "tip", guided_dofs, 2, &guide));
    CHECK(torchfea_function_Assembly_add_boundary(assembly, boundary, "base"));
    CHECK(torchfea_function_Assembly_add_boundary(assembly, guide, "guide"));
    CHECK(torchfea_create_pressure("instance", "face", .02, &pressure));
    CHECK(torchfea_function_Assembly_add_load(assembly, pressure, "pressure"));

    /* Registrations retain ownership after the caller releases its wrappers. */
    CHECK(torchfea_destroy_instance(instance));
    CHECK(torchfea_destroy_boundary_condition(boundary));
    CHECK(torchfea_destroy_boundary_condition(guide));
    CHECK(torchfea_destroy_c3d4(element));
    CHECK(torchfea_destroy_part(part));
    CHECK(torchfea_destroy_tensor(node_tensor));
    CHECK(torchfea_destroy_tensor(cell_tensor));
    CHECK(torchfea_destroy_tensor(labels));
    CHECK(torchfea_destroy_tensor(base));
    CHECK(torchfea_destroy_tensor(tip));
    CHECK(torchfea_destroy_tensor(c10));
    CHECK(torchfea_destroy_tensor(c01));
    CHECK(torchfea_destroy_tensor(kappa));

    CHECK(torchfea_function_FEAController_solve(controller, NULL, 1, 1, &states[0]));
    {
        torchfea_handle_tensor *gc = NULL;
        torchfea_handle_tensor *rebuilt = NULL;
        torchfea_handle_tensor **blocks = NULL;
        torchfea_handle_instance *placed = NULL;
        torchfea_handle_part *mesh = NULL;
        torchfea_handle_base_surface *surface = NULL;
        torchfea_handle_tensor *coordinates = NULL;
        torchfea_handle_tensor *normal = NULL;
        size_t block_count = 0;
        size_t block_index;
        size_t surface_count = 0;
        int64_t instance_index = -1;
        CHECK(torchfea_function_StaticResult_get_gc(states[0], &gc));
        CHECK(torchfea_function_Assembly_get_rgc_count(assembly, &block_count));
        REQUIRE(block_count > 0);
        blocks = (torchfea_handle_tensor **)calloc(block_count, sizeof(*blocks));
        REQUIRE(blocks != NULL);
        CHECK(torchfea_function_Assembly_gc_to_rgc(assembly, gc, block_count, blocks));
        CHECK(torchfea_function_Assembly_rgc_to_gc(
            assembly, (const torchfea_handle_tensor *const *)blocks, block_count, &rebuilt));
        REQUIRE(fabs(number(gc) - number(rebuilt)) < 1e-14);
        CHECK(torchfea_function_Assembly_get_instance(assembly, "instance", &placed));
        CHECK(torchfea_function_BaseObj_get_rgc_index(placed, &instance_index));
        REQUIRE(instance_index >= 0 && (size_t)instance_index < block_count);
        CHECK(torchfea_function_Assembly_get_part(assembly, "solid", &mesh));
        CHECK(torchfea_function_Part_get_surface_count(mesh, "face", &surface_count));
        REQUIRE(surface_count == 1);
        CHECK(torchfea_function_Part_get_surface(mesh, "face", 0, &surface));
        CHECK(torchfea_function_Part_get_nodes(mesh, &coordinates));
        CHECK(torchfea_function_BaseSurface_get_gaussian_normal(surface, coordinates, &normal));
        CHECK(torchfea_destroy_tensor(normal));
        CHECK(torchfea_destroy_tensor(coordinates));
        CHECK(torchfea_destroy_base_surface(surface));
        CHECK(torchfea_destroy_part(mesh));
        CHECK(torchfea_destroy_instance(placed));
        for (block_index = 0; block_index < block_count; ++block_index)
        {
            CHECK(torchfea_destroy_tensor(blocks[block_index]));
        }
        free(blocks);
        CHECK(torchfea_destroy_tensor(rebuilt));
        CHECK(torchfea_destroy_tensor(gc));
    }
    CHECK(torchfea_function_FEAController_save_model(controller, p_argv[1]));
    CHECK(torchfea_function_StaticResult_save(states[0], p_argv[2]));
    {
        torchfea_handle_fea_inp *exported = NULL;
        torchfea_handle_fea_inp *parsed = NULL;
        torchfea_handle_fea_controller *imported = NULL;
        torchfea_handle_assembly *imported_assembly = NULL;
        size_t capacity = 0;
        size_t part_count = 0;
        char *text = NULL;
        CHECK(torchfea_function_FeaInp_from_controller(controller, 0, &exported));
        CHECK(torchfea_function_FeaInp_to_text(exported, NULL, 0, &capacity));
        text = (char *)malloc(capacity);
        REQUIRE(text != NULL);
        CHECK(torchfea_function_FeaInp_to_text(exported, text, capacity, &capacity));
        CHECK(torchfea_create_fea_inp(&parsed));
        CHECK(torchfea_function_FeaInp_read_text(parsed, text));
        REQUIRE(torchfea_function_FeaInp_to_controller(parsed, 1, &imported) == TORCHFEA_INVALID_ARGUMENT);
        REQUIRE(imported == NULL);
        CHECK(torchfea_function_FeaInp_read_text(
            parsed,
            "*Part, name=solid\n*Node\n1,0,0,0\n2,1,0,0\n3,0,1,0\n4,0,0,1\n"
            "*Element, type=C3D4, elset=tet\n41,1,2,3,4\n"
            "*Solid Section, elset=tet, material=material\n,\n*End Part\n"
            "*Material, name=material\n*Elastic\n15,.25\n"));
        CHECK(torchfea_function_FeaInp_to_controller(parsed, 1, &imported));
        CHECK(torchfea_function_FEAController_get_assembly(imported, &imported_assembly));
        CHECK(torchfea_function_Assembly_get_object_count(imported_assembly, TORCHFEA_PARTS, &part_count));
        REQUIRE(part_count == 1);
        free(text);
        CHECK(torchfea_destroy_assembly(imported_assembly));
        CHECK(torchfea_destroy_fea_controller(imported));
        CHECK(torchfea_destroy_fea_inp(parsed));
        CHECK(torchfea_destroy_fea_inp(exported));
    }
    {
        torchfea_handle_fea_controller *loaded = NULL;
        torchfea_handle_static_result *restored = NULL;
        torchfea_handle_static_result *solved = NULL;
        torchfea_handle_tensor *original_gc = NULL;
        torchfea_handle_tensor *restored_gc = NULL;
        int converged = 0;
        CHECK(torchfea_function_FEAController_load_model(p_argv[1], &loaded));
        CHECK(torchfea_function_FEAController_solve(loaded, NULL, 0, 0, &solved));
        CHECK(torchfea_function_StaticResult_get_converged(solved, &converged));
        REQUIRE(converged);
        CHECK(torchfea_function_StaticResult_load(p_argv[2], &restored));
        CHECK(torchfea_function_StaticResult_get_gc(states[0], &original_gc));
        CHECK(torchfea_function_StaticResult_get_gc(restored, &restored_gc));
        REQUIRE(fabs(number(original_gc) - number(restored_gc)) < 1e-7);
        CHECK(torchfea_destroy_tensor(original_gc));
        CHECK(torchfea_destroy_tensor(restored_gc));
        CHECK(torchfea_destroy_static_result(restored));
        CHECK(torchfea_destroy_static_result(solved));
        CHECK(torchfea_destroy_fea_controller(loaded));
    }
    CHECK(torchfea_destroy_static_result(states[0]));
    states[0] = NULL;
    context.m_material = material;
    context.m_mode = 0;
    context.m_check_borrowed = 0;
    for (mode = 0; mode < 3; ++mode)
    {
        const double step = 2e-5;
        double difference;
        double derivative;
        torchfea_handle_tensor *gradient = NULL;
        torchfea_handle_tensor *load_value = pressure_parameter(.02);
        context.m_mode = mode;
        difference = (evaluate(controller, assembly, pressure, &context, design_value + step) -
                      evaluate(controller, assembly, pressure, &context, design_value - step)) /
                     (2. * step);
        CHECK(apply_design(assembly, design, &context));
        CHECK(torchfea_function_BaseLoad_set_parameters(pressure, load_value));
        CHECK(torchfea_function_FEAController_solve(controller, NULL, 1, mode != 0, &states[0]));
        if (mode == 0)
        {
            context.m_check_borrowed = 1;
            CHECK(torchfea_function_StaticImplicitSolver_get_sensitivity(
                solver, states[0], design, apply_design, objective, &context, &gradient));
        }
        else if (mode == 1)
        {
            CHECK(torchfea_function_StaticImplicitSolver_get_jacobian_sensitivity(
                solver, states[0], design, load_names, 1, apply_design, objective, &context, &gradient));
        }
        else
        {
            torchfea_handle_tensor *second_pressure = pressure_parameter(.03);
            CHECK(torchfea_function_BaseLoad_set_parameters(pressure, second_pressure));
            CHECK(torchfea_function_FEAController_solve(controller, NULL, 1, 1, &states[1]));
            CHECK(torchfea_function_StaticImplicitSolver_get_jacobian_sensitivity_multistep(
                solver,
                (const torchfea_handle_static_result *const *)states,
                2,
                design,
                load_names,
                1,
                apply_design,
                objective,
                &context,
                &gradient));
            CHECK(torchfea_destroy_tensor(second_pressure));
        }
        derivative = number(gradient);
        REQUIRE(fabs(derivative - difference) < 2e-6 * (1. + fabs(difference)));
        CHECK(torchfea_destroy_tensor(gradient));
        CHECK(torchfea_destroy_tensor(load_value));
        CHECK(torchfea_destroy_static_result(states[0]));
        CHECK(torchfea_destroy_static_result(states[1]));
        states[0] = NULL;
        states[1] = NULL;
    }
    {
        torchfea_handle_tensor *gradient = NULL;
        torchfea_handle_tensor *output = (torchfea_handle_tensor *)(uintptr_t)1;
        size_t required_size = 0;
        char tiny[1];
        CHECK(torchfea_function_FEAController_solve(controller, NULL, 1, 0, &states[0]));
        REQUIRE(torchfea_function_StaticImplicitSolver_get_sensitivity(
                    solver, states[0], design, apply_design, failing_objective, &context, &gradient) ==
                TORCHFEA_CALLBACK_ERROR);
        REQUIRE(gradient == NULL);
        REQUIRE(strlen(torchfea_function_Runtime_get_last_error()) > 0);
        REQUIRE(torchfea_function_Tensor_clone(NULL, &output) == TORCHFEA_INVALID_ARGUMENT);
        REQUIRE(output == NULL);
        REQUIRE(torchfea_function_Part_get_nodes(solver, &output) == TORCHFEA_INVALID_ARGUMENT);
        REQUIRE(output == NULL);
        CHECK(torchfea_function_Serializable_get_class_name(material, NULL, 0, &required_size));
        REQUIRE(required_size > 1);
        REQUIRE(torchfea_function_Serializable_get_class_name(material, tiny, sizeof(tiny), &required_size) ==
                TORCHFEA_BUFFER_TOO_SMALL);
        REQUIRE(tiny[0] == '\0');
        CHECK(torchfea_destroy_tensor(NULL));
        REQUIRE(strlen(torchfea_function_Runtime_get_last_error()) == 0);
        CHECK(torchfea_destroy_static_result(states[0]));
    }
    CHECK(torchfea_destroy_tensor(design));
    {
        const int64_t indices[] = {0, 0, 1, 0, 0, 1};
        const int64_t index_shape[] = {2, 3};
        const int64_t values_shape[] = {3};
        const int64_t rhs_shape[] = {2};
        const double values[] = {1., 1., 3.};
        const double rhs[] = {2., 6.};
        double solution[] = {0., 0.};
        torchfea_handle_tensor *index_tensor = NULL;
        torchfea_handle_tensor *value_tensor = NULL;
        torchfea_handle_tensor *rhs_tensor = NULL;
        torchfea_handle_tensor *answer = NULL;
        torchfea_handle_sparse_solver *direct = NULL;
        CHECK(torchfea_create_tensor(
            indices, sizeof(indices), index_shape, 2, TORCHFEA_INT64, NULL, 0, &index_tensor));
        CHECK(torchfea_create_tensor(
            values, sizeof(values), values_shape, 1, TORCHFEA_FLOAT64, NULL, 0, &value_tensor));
        CHECK(torchfea_create_tensor(rhs, sizeof(rhs), rhs_shape, 1, TORCHFEA_FLOAT64, NULL, 0, &rhs_tensor));
        CHECK(torchfea_function_SparseSolver_from_coo(index_tensor, value_tensor, 2, "scipy", &direct));
        CHECK(torchfea_destroy_tensor(index_tensor));
        CHECK(torchfea_destroy_tensor(value_tensor));
        CHECK(torchfea_function_SparseSolver_solve(direct, rhs_tensor, NULL, 1e-8, 100, &answer));
        CHECK(torchfea_function_Tensor_copy_data(answer, solution, sizeof(solution)));
        REQUIRE(fabs(solution[0] - 1.) < 1e-12 && fabs(solution[1] - 2.) < 1e-12);
        CHECK(torchfea_destroy_tensor(answer));
        CHECK(torchfea_destroy_tensor(rhs_tensor));
        CHECK(torchfea_destroy_sparse_solver(direct));
    }
    CHECK(torchfea_destroy_pressure(pressure));
    CHECK(torchfea_destroy_mooney_rivlin(material));
    CHECK(torchfea_destroy_static_implicit_solver(solver));
    CHECK(torchfea_destroy_assembly(assembly));
    CHECK(torchfea_destroy_fea_controller(controller));
    return EXIT_SUCCESS;
}
