#include <torchfea.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

/// Seeds the objective J = GC[-1], with zero direct dependence on the design.
///
/// @param[in] context Caller-owned data passed through to the callbacks.
/// @param[in] gc Independent generalized coordinates.
/// @param[in] n N.
/// @param[in] design Tensor of design variables to differentiate.
/// @param[in] count Number of entries in the supplied buffer.
/// @return Objective.
static bool objective(void *context, double *gc, size_t n, double *design, size_t count)
{
    (void)context;
    if (n != 3 || count != 1) return false;
    gc[0] = gc[1] = design[0] = 0.;
    gc[2] = 1.;
    return true;
}

/// Differentiates W.T R through the graph retained by the native assembly.
///
/// @param[in] context Caller-owned data passed through to the callbacks.
/// @param[in] w W.
/// @param[in] n N.
/// @param[in] design Tensor of design variables to differentiate.
/// @param[in] count Number of entries in the supplied buffer.
/// @return W.T R through the graph retained by the native assembly.
static bool work(void *context, const double *w, size_t n, double *design, size_t count)
{
    return count == 1 && torchfea_graph_backward(context, (torchfea_array){w,n}, NULL, NULL, design) == TORCHFEA_OK;
}

/// Checks that the C99 archive API owns its inputs and preserves an existing file after a failed save.
/// @param[in] p_path Output path in the test build directory.
/// @return True when the descriptor and raw array are intact.
static bool archive_round_trip(const char *p_path)
{
    const char descriptor[] = "{\"array\":[0,\"|u1\",[3]]}";
    const uint8_t values[] = {7, 0, 255};
    const torchfea_bytes buffer = {values, sizeof(values)};
    torchfea_bytes field = {0};
    torchfea_archive_record *record = NULL;
    const bool ok =
        torchfea_archive_write_record(p_path, descriptor, sizeof(descriptor)-1, &buffer, 1, NULL, NULL, false) == TORCHFEA_OK &&
        torchfea_archive_write_record(p_path, "{", 1, NULL, 0, NULL, NULL, false) != TORCHFEA_OK &&
        torchfea_archive_read_record(p_path, &record) == TORCHFEA_OK && record &&
        torchfea_archive_record_view(record, 0, &field) == TORCHFEA_OK &&
        field.m_count == sizeof(descriptor)-1 && memcmp(field.m_data, descriptor, field.m_count) == 0 &&
        torchfea_archive_record_view(record, 1, &field) == TORCHFEA_OK &&
        field.m_count == sizeof(values) && memcmp(field.m_data, values, field.m_count) == 0 &&
        torchfea_archive_record_view(record, 2, &field) != TORCHFEA_OK;
    torchfea_archive_free_record(record);
    return ok;
}

/// Supplies a scalar from slot zero to the standalone document writer.
static int scalar_source(void *p_context, int p_operation, const torchfea_value *p_input,
                         torchfea_value_result **p_output)
{
    (void)p_context;
    if (p_operation != TORCHFEA_RECORD_SOURCE || p_input->m_kind != TORCHFEA_INTEGER || p_input->m_integer != 0)
        return 0;
    const torchfea_value fields[] = {{.m_kind = TORCHFEA_STRING, .m_data = "json", .m_count = 4},
                                     {.m_kind = TORCHFEA_STRING, .m_data = "42", .m_count = 2}};
    const torchfea_value source = {.m_kind = TORCHFEA_TUPLE, .m_data = fields, .m_count = 2};
    return torchfea_value_copy(&source, p_output) == TORCHFEA_OK;
}

/// Checks that class persistence rules and portable document encoding work in a C-only process.
static bool native_record_schema(void)
{
    const char tag[] = "Serializable.Assembly";
    const torchfea_value args[] = {{.m_kind = TORCHFEA_STRING, .m_data = tag, .m_count = sizeof(tag) - 1},
                                   {.m_kind = TORCHFEA_LIST}, {.m_kind = TORCHFEA_LIST}, {.m_kind = TORCHFEA_LIST}};
    const torchfea_call schema_call = {args, 4, NULL, NULL};
    const torchfea_call writer = {NULL, 0, scalar_source, NULL};
    torchfea_value_result *result = NULL;
    if (torchfea_archive_fields(&schema_call, &result) != TORCHFEA_OK)
        return false;
    const torchfea_value *schema = torchfea_value_view(result);
    bool ok = schema->m_kind == TORCHFEA_TUPLE && schema->m_count == 3;
    if (ok)
    {
        const torchfea_value *fields = schema->m_data;
        ok = fields[0].m_count == 6 && fields[1].m_count == 6;
    }
    torchfea_value_free(result);
    result = NULL;
    if (ok && torchfea_archive_encode_document(&writer, &result) == TORCHFEA_OK)
    {
        const torchfea_value *document = torchfea_value_view(result);
        ok = document->m_kind == TORCHFEA_STRING && document->m_count == 2 && memcmp(document->m_data, "42", 2) == 0;
    }
    else ok = false;
    torchfea_value_free(result);
    return ok;
}

/// Exercises editable objects and tensor ownership through the public C header alone.
/// @param[in] p_model Model with an initialized pressure load at index zero.
/// @return True if releasing the original references leaves the field readable.
static bool tensor_field_round_trip(const torchfea_model *p_model)
{
    void *load = NULL, *managed = NULL, *restored = NULL, *fields = NULL;
    torchfea_value_result *owner = NULL, *reply = NULL;
    torchfea_value args[3] = {{0}};
    torchfea_call call = {args, 1, NULL, NULL};
    bool ok = false;
    args[0] = (torchfea_value){.m_kind = TORCHFEA_STRING, .m_data = "Pressure", .m_count = 8};
    if (torchfea_definition_fields_create(&call, &owner) != TORCHFEA_OK)
        goto finish;
    fields = torchfea_object_retain(torchfea_value_view(owner)->m_data);
    torchfea_value_free(owner);
    owner = NULL;
    if (!fields || strcmp(torchfea_object_type(fields), "DefinitionFields") ||
        torchfea_assembly_get_load_tensor(p_model, 0, &load) != TORCHFEA_OK ||
        torchfea_tensor_to_dlpack(load, &managed) != TORCHFEA_OK ||
        torchfea_tensor_from_dlpack(managed, &restored) != TORCHFEA_OK)
        goto finish;
    args[0] = (torchfea_value){.m_kind = TORCHFEA_OBJECT, .m_data = fields};
    args[1] = (torchfea_value){.m_kind = TORCHFEA_STRING, .m_data = "load", .m_count = 4};
    args[2] = (torchfea_value){.m_kind = TORCHFEA_TENSOR, .m_data = restored};
    call.m_count = 3;
    if (torchfea_definition_fields_set(&call, &reply) != TORCHFEA_OK)
        goto finish;
    torchfea_value_free(reply);
    reply = NULL;
    args[1] = args[2];
    call.m_count = 2;
    if (torchfea_base_load_set_parameters(&call, &reply) != TORCHFEA_OK)
        goto finish;
    torchfea_value_free(reply);
    reply = NULL;
    torchfea_tensor_free(restored);
    restored = NULL;
    torchfea_tensor_free(load);
    load = NULL;
    call.m_count = 2;
    args[1] = (torchfea_value){.m_kind = TORCHFEA_STRING, .m_data = "load", .m_count = 4};
    if (torchfea_definition_fields_get(&call, &reply) != TORCHFEA_OK ||
        torchfea_value_view(reply)->m_kind != TORCHFEA_TENSOR)
        goto finish;
    torchfea_value_free(reply);
    reply = NULL;
    call.m_count = 1;
    if (torchfea_body_force_get_element_name(&call, &reply) != TORCHFEA_INVALID_ARGUMENT)
        goto finish;
    if (torchfea_base_load_get_parameters(&call, &reply) == TORCHFEA_OK)
        ok = torchfea_value_view(reply)->m_kind == TORCHFEA_TENSOR;
finish:
    torchfea_value_free(reply);
    torchfea_value_free(owner);
    torchfea_object_free(fields);
    torchfea_tensor_free(restored);
    torchfea_tensor_free(load);
    return ok;
}

/// Constructs a default body load from C and reads its initialized definition.
static bool construct_body_force(void)
{
    torchfea_value args[4] = {{.m_kind = TORCHFEA_STRING, .m_data = "BodyForce", .m_count = 9}};
    torchfea_call call = {args, 1, NULL, NULL};
    torchfea_value_result *owner = NULL, *reply = NULL;
    bool ok = false;
    if (torchfea_definition_fields_create(&call, &owner) != TORCHFEA_OK) goto finish;
    args[0] = *torchfea_value_view(owner);
    args[1] = (torchfea_value){.m_kind = TORCHFEA_STRING, .m_data = "mesh", .m_count = 4};
    args[2] = (torchfea_value){.m_kind = TORCHFEA_STRING, .m_data = "solid", .m_count = 5};
    call.m_count = 4;
    if (torchfea_body_force_init(&call, &reply) != TORCHFEA_OK) goto finish;
    torchfea_value_free(reply);
    reply = NULL;
    call.m_count = 1;
    if (torchfea_body_force_get_element_name(&call, &reply) != TORCHFEA_OK) goto finish;
    const torchfea_value *name = torchfea_value_view(reply);
    if (name->m_kind != TORCHFEA_STRING || name->m_count != 5 || memcmp(name->m_data, "solid", 5)) goto finish;
    torchfea_value_free(reply);
    reply = NULL;
    ok = torchfea_body_force_get_force_density(&call, &reply) == TORCHFEA_OK &&
         torchfea_value_view(reply)->m_kind == TORCHFEA_TENSOR;
finish:
    torchfea_value_free(reply);
    torchfea_value_free(owner);
    return ok;
}

/// Checks header compatibility, owned result lifetime and an equilibrium pressure adjoint.
/// @param[in] p_argc Number of arguments, including the executable.
/// @param[in] p_argv Fixture path in argument one and temporary archive path in argument two.
/// @return Zero on success, or a nonzero exit code on failure.
int main(int p_argc, char **p_argv)
{
    torchfea_model *model = NULL;
    torchfea_result *result = NULL;
    torchfea_mesh_view mesh = {0};
    torchfea_result_info info = {0};
    double displacement[12] = {0};
    double gc[3], residual[3], load = 0.06;
    size_t size = 0;
    torchfea_graph *graph = NULL;
    double gradient = 0;
    int status = 1;
    if (p_argc != 3 || torchfea_library_version() != TORCHFEA_ABI_VERSION || !construct_body_force() || !native_record_schema() || !archive_round_trip(p_argv[2]))
    {
        return 1;
    }
    const char definition[] = "{\"root\":7,\"classes\":{}}";
    const char source[] = "*Node\n1, 0, 0, 0\n";
    uint32_t hashes[2];
    char *document = NULL;
    size_t length = 0;
    if (torchfea_definition_hash(definition, sizeof(definition)-1, NULL, 0, false, hashes) != TORCHFEA_OK ||
        hashes[0] != hashes[1] ||
        torchfea_inp_parse_document(source, sizeof(source)-1, &document, &length) != TORCHFEA_OK ||
        length == 0 || document[0] != '[')
    {
        torchfea_library_free_bytes(document);
        goto finish;
    }
    torchfea_library_free_bytes(document);
    if (torchfea_model_read_inp(p_argv[1], &model) != TORCHFEA_OK ||
        torchfea_assembly_get_mesh(model, "Loaded", &mesh) != TORCHFEA_OK || mesh.m_node_count != 4 ||
        mesh.m_face_count != 1 || torchfea_assembly_fix_nodes(model, "Tet", "Fixed") != TORCHFEA_OK ||
        torchfea_assembly_add_pressure(model, "Tet", "Loaded", 0.06, "pressure-1") != TORCHFEA_OK ||
        torchfea_assembly_add_pressure(model, "Tet", "Loaded", 0.06, "pressure-1") !=
            TORCHFEA_INVALID_ARGUMENT ||
        torchfea_static_solver_solve(model, NULL, 0, 1e-12, NULL, &result) != TORCHFEA_OK)
    {
        goto finish;
    }
    if (!tensor_field_round_trip(model) || torchfea_result_coordinates(result, gc, 3, &size) != TORCHFEA_OK || size != 3 ||
        torchfea_assembly_field(model, TORCHFEA_FORCE, (torchfea_array){gc,3},
                               (torchfea_array){mesh.m_nodes,12}, (torchfea_array){&load,1},
                               residual, 3, &graph) != TORCHFEA_OK ||
        torchfea_static_solver_get_sensitivity(model, (torchfea_array){gc,3}, objective, work, graph, &gradient, 1) != TORCHFEA_OK)
        goto finish;
    torchfea_model_free(model);
    model = NULL;
    if (torchfea_result_get_info(result, &info) == TORCHFEA_OK && info.m_node_count == 4 &&
        info.m_max_residual < 1e-10 &&
        torchfea_result_displacement(result, displacement, 11) == TORCHFEA_INVALID_ARGUMENT &&
        torchfea_result_displacement(result, displacement, 12) == TORCHFEA_OK && displacement[11] < 0 &&
        isfinite(gradient) &&
        gradient < 0)
    {
        status = 0;
    }
finish:
    if (status)
    {
        fprintf(stderr, "Native ABI test failed: %s\n", torchfea_library_error());
    }
    torchfea_graph_free(graph);
    torchfea_result_free(result);
    torchfea_model_free(model);
    return status;
}
