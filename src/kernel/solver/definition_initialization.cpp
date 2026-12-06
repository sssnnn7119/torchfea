#include "solver/definition_initialization.h"

namespace torchfea
{

    void initialize_dynamic_explicit_solver(DefinitionFields &p_fields, double p_time_end,
                                            double p_time_per_storage)
    {
        p_fields.write(&DynamicSolverMembers::m_time_end, p_time_end);
        p_fields.write(&DynamicSolverMembers::m_time_per_storage, p_time_per_storage);
        p_fields.write(&DynamicSolverMembers::m_next_storage_time, 0.);
        p_fields.write(&DynamicSolverMembers::m_delta_t, 0.);
    }

    void initialize_dynamic_implicit_solver(DefinitionFields &p_fields, int64_t p_maximum_iteration,
                                            double p_time_step, double p_time_end, double p_tol_error)
    {
        p_fields.write(&SolverMembers::m_maximum_iteration, p_maximum_iteration);
        p_fields.write(&DynamicSolverMembers::m_delta_t, p_time_step);
        p_fields.write(&DynamicSolverMembers::m_time_end, p_time_end);
        p_fields.write(&SolverMembers::m_tol_error, p_tol_error);
        p_fields.write(&DynamicSolverMembers::m_beta, 0.25);
        p_fields.write(&DynamicSolverMembers::m_gamma, 0.5);
    }

    void initialize_static_implicit_solver(DefinitionFields &p_fields, int64_t p_maximum_iteration,
                                           double p_tol_error, double p_initial_increment,
                                           double p_maximum_increment, double p_minimum_increment,
                                           double p_cutback_factor, double p_growth_factor,
                                           int64_t p_maximum_cutbacks, const std::string &p_device)
    {
        TORCH_CHECK_VALUE(0 < p_initial_increment && p_initial_increment <= 1 && 0 < p_minimum_increment &&
                              p_minimum_increment <= p_maximum_increment && p_maximum_increment <= 1,
                          "Invalid load increment limits");
        TORCH_CHECK_VALUE(0 < p_cutback_factor && p_cutback_factor < 1 && p_growth_factor >= 1 &&
                              p_maximum_cutbacks >= 0,
                          "Invalid load cutback or growth controls");
        p_fields.write(&SolverMembers::m_maximum_iteration, p_maximum_iteration);
        p_fields.write(&SolverMembers::m_tol_error, p_tol_error);
        p_fields.write(&SolverMembers::m_initial_increment, p_initial_increment);
        p_fields.write(&SolverMembers::m_maximum_increment, p_maximum_increment);
        p_fields.write(&SolverMembers::m_minimum_increment, p_minimum_increment);
        p_fields.write(&SolverMembers::m_cutback_factor, p_cutback_factor);
        p_fields.write(&SolverMembers::m_growth_factor, p_growth_factor);
        p_fields.write(&SolverMembers::m_maximum_cutbacks, p_maximum_cutbacks);
        p_fields.write(&SolverMembers::m_device, c10::Device(p_device).str());
    }

}
