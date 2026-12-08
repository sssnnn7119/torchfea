#pragma once
#include "bindings/definition_fields.h"

namespace torchfea
{
    /// Initializes StaticImplicitSolver from its public constructor arguments.
    void initialize_static_implicit_solver(DefinitionFields &p_fields, int64_t p_maximum_iteration,
                                           double p_tol_error, double p_initial_increment,
                                           double p_maximum_increment, double p_minimum_increment,
                                           double p_cutback_factor, double p_growth_factor,
                                           int64_t p_maximum_cutbacks, const std::string &p_device);

}
