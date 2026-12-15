#include "torchfea.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/// Reports the source location and the last native error for a failed API check.
/// @param[in] p_ok Whether the check succeeded.
/// @param[in] p_line Line of the failing API call or assertion.
static void check(int p_ok, int p_line)
{
    if (!p_ok)
    {
        fprintf(stderr, "Legacy import failed at line %d. %s\n", p_line, torchfea_function_Error_get_last_error());
        exit(EXIT_FAILURE);
    }
}

/// Restores the worker settings and legacy step from the converted model archive.
/// @param[in] argc Argument count including the executable.
/// @param[in] argv Executable and legacy model path.
/// @return Zero on success.
int main(int argc, char **argv)
{
    check(argc == 2, __LINE__);
    const char *devices[] = {"cpu", "cpu"};
    torchfea_handle_fea_controller *controller;
    check(torchfea_function_Compat_load_legacy_model(argv[1], devices, 2, &controller) == TORCHFEA_OK, __LINE__);
    int32_t built;
    check(torchfea_function_FEAController_has_assembly(controller, &built) == TORCHFEA_OK && !built, __LINE__);
    check(torchfea_function_FEAController_save_model(controller, "compat_capi.tfea") == TORCHFEA_OK, __LINE__);
    torchfea_destroy_FEAController(controller);

    check(torchfea_function_FEAController_load_model("compat_capi.tfea", NULL, 0, &controller) == TORCHFEA_OK,
          __LINE__);
    torchfea_handle_static_implicit_solver *solver;
    check(torchfea_function_FEAController_get_solver(controller, &solver) == TORCHFEA_OK, __LINE__);
    torchfea_static_options options;
    check(torchfea_function_StaticImplicitSolver_get_options(solver, &options) == TORCHFEA_OK, __LINE__);
    check(options.m_worker_count == 2 && strcmp(options.m_worker_devices[1], "cpu") == 0, __LINE__);
    size_t count;
    check(torchfea_function_StaticImplicitSolver_get_step_count(solver, &count) == TORCHFEA_OK && count == 1, __LINE__);
    const char *name;
    check(torchfea_function_StaticImplicitSolver_get_step_name(solver, 0, &name) == TORCHFEA_OK, __LINE__);
    check(strcmp(name, "legacy") == 0, __LINE__);

    torchfea_handle_fea_controller *invalid = controller;
    check(torchfea_function_Compat_load_legacy_model(argv[1], NULL, 1, &invalid) == TORCHFEA_INVALID_ARGUMENT,
          __LINE__);
    check(invalid == NULL, __LINE__);
    torchfea_destroy_FEAController(controller);
    return EXIT_SUCCESS;
}
