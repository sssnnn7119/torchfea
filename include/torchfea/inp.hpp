#pragma once

#include "controller.hpp"

namespace torchfea::api
{
    /// Abaqus input deck and model conversion.
    class FeaInp : public detail::Handle<torchfea_handle_fea_inp, torchfea_destroy_FeaInp>
    {
    public:
        using Handle::Handle;

        /// Parses an Abaqus input deck.
        /// @param[in] p_path Required UTF-8 file path.
        /// @return An owned FeaInp handle.
        [[nodiscard]] static FeaInp from_inp(const std::string &p_path)
        {
            return FeaInp(detail::output<torchfea_handle_fea_inp *>(torchfea_function_FeaInp_from_inp, p_path.c_str()));
        }

        /// Imports one named part with its materials, sets and part-local surfaces.
        /// @param[in] p_name Exact UTF-8 part name.
        /// @return An owned PartDefinition handle.
        [[nodiscard]] PartDefinition to_part(const std::string &p_name) const
        {
            return PartDefinition(detail::output<torchfea_handle_part_definition *>(torchfea_function_FeaInp_to_part,
                                                                                    this->get(), p_name.c_str()));
        }

        /// Imports model definitions with a default solver and no steps.
        /// @param[in] p_create_instance One to include assembly definitions, zero for parts only.
        /// @return An owned FEAController handle.
        [[nodiscard]] FEAController to_controller(bool p_create_instance) const
        {
            return FEAController(detail::output<torchfea_handle_fea_controller *>(
                torchfea_function_FeaInp_to_controller, this->get(), p_create_instance));
        }

        /// Exports a model and its steps using the native default export settings.
        /// @param[in] p_controller Required FEAController handle.
        /// @return An owned FeaInp handle.
        [[nodiscard]] static FeaInp from_controller(const FEAController &p_controller)
        {
            return FeaInp(detail::output<torchfea_handle_fea_inp *>(torchfea_function_FeaInp_from_controller,
                                                                    p_controller.get()));
        }

        /// Writes the source-preserving input deck.
        /// @param[in] p_path Required UTF-8 file path.
        void to_inp(const std::string &p_path) const
        {
            detail::check(torchfea_function_FeaInp_to_inp(this->get(), p_path.c_str()));
        }

        /// Exports a model with explicit native INP step and interaction settings.
        /// @param[in] p_controller Required live fea controller handle.
        /// @param[in] p_nlgeom One for geometric nonlinearity or zero to disable.
        /// @param[in] p_initial_increment First load increment.
        /// @param[in] p_minimum_increment Minimum accepted increment.
        /// @param[in] p_maximum_increment Maximum accepted increment.
        /// @param[in] p_maximum_increments Maximum number of increments per step.
        /// @param[in] p_native_interactions One for native Abaqus interaction mappings, zero for TorchFEA
        /// records.
        /// @return An owned FeaInp handle.
        [[nodiscard]] static FeaInp from_controller_with_options(const FEAController &p_controller, bool p_nlgeom,
                                                                 double p_initial_increment, double p_minimum_increment,
                                                                 double p_maximum_increment,
                                                                 std::int64_t p_maximum_increments,
                                                                 bool p_native_interactions)
        {
            return FeaInp(detail::output<torchfea_handle_fea_inp *>(
                torchfea_function_FeaInp_from_controller_with_options, p_controller.get(), p_nlgeom,
                p_initial_increment, p_minimum_increment, p_maximum_increment, p_maximum_increments,
                p_native_interactions));
        }
    };
}
