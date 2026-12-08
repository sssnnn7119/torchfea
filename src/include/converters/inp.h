#pragma once

#include "controller.h"

namespace torchfea
{
    /// Creates an editable Abaqus static job from the undeformed assembly.
    ///
    /// @param[in] p_controller Native model to convert.
    /// @param[in] p_nlgeom Enable geometric nonlinearity in the Abaqus step.
    /// @param[in] p_initial_increment Initial load increment.
    /// @param[in] p_minimum_increment Smallest permitted load increment.
    /// @param[in] p_maximum_increment Largest permitted load increment.
    /// @param[in] p_maximum_increments Maximum increments in the static step.
    /// @param[in] p_native_interactions Allow ideal connector representations for penalty joints.
    /// @return Abaqus deck with shared, editable keyword views.
    inp::FEA_INP controller_to_inp(const FEAController &p_controller, bool p_nlgeom = true,
                                   double p_initial_increment = .1, double p_minimum_increment = 1e-6,
                                   double p_maximum_increment = .1, int64_t p_maximum_increments = 1000,
                                   bool p_native_interactions = false);
    /// Imports the numeric solid parts, material assignments, named sets and faces of an Abaqus deck.
    ///
    /// @param[in] p_inp Parsed Abaqus input model.
    /// @param[in] p_create_instance Create one identity-transform instance for each imported part.
    /// @return Controller owning the imported assembly.
    std::shared_ptr<FEAController> inp_to_controller(const inp::FEA_INP &p_inp,
                                                     bool p_create_instance = true);
    /// Imports an Abaqus deck through the package-level Python entry point.
    ///
    /// @param[in] p_inp Parsed model.
    /// @param[in] p_create_instance Create one instance per part.
    /// @return Controller containing the imported assembly.
    inline std::shared_ptr<FEAController> from_inp(const inp::FEA_INP &p_inp,
                                                   const bool p_create_instance = true)
    {
        return inp_to_controller(p_inp, p_create_instance);
    }
} // namespace torchfea
