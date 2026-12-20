#pragma once

#include "tensor.hpp"

namespace torchfea::api
{
    /// Rigid placement of a named part.
    class InstanceDefinition
        : public detail::Handle<torchfea_handle_instance_definition, torchfea_destroy_InstanceDefinition>
    {
    public:
        using Handle::Handle;

        /// Places a named part in the assembly.
        /// @param[in] p_part_name Required part name.
        /// @param[in] p_translation Translation [3] or nullptr for zero.
        /// @param[in] p_rotation Rotation vector [3] in radians or nullptr for zero.
        explicit InstanceDefinition(const std::string &p_part_name, const Tensor *p_translation = nullptr,
                                    const Tensor *p_rotation = nullptr)
            : Handle(detail::output<torchfea_handle_instance_definition *>(
                  torchfea_create_InstanceDefinition, p_part_name.c_str(),
                  p_translation ? p_translation->get() : nullptr, p_rotation ? p_rotation->get() : nullptr))
        {
        }

        /// Reads the name of the source part.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_part_name() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_InstanceDefinition_get_part_name, this->get()));
        }

        /// Reads translation from InstanceDefinition.
        /// @return Translation tensor.
        [[nodiscard]] Tensor get_translation() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_InstanceDefinition_get_translation,
                                                                   this->get()));
        }

        /// Reads rotation from InstanceDefinition.
        /// @return Rotation tensor.
        [[nodiscard]] Tensor get_rotation() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_InstanceDefinition_get_rotation,
                                                                   this->get()));
        }
    };

    /// Reference point with six generalized degrees of freedom.
    class ReferencePointDefinition
        : public detail::Handle<torchfea_handle_reference_point_definition, torchfea_destroy_ReferencePointDefinition>
    {
    public:
        using Handle::Handle;

        /// Defines a reference point with six full coordinates.
        /// @param[in] p_node Reference coordinates [3].
        explicit ReferencePointDefinition(const Tensor &p_node)
            : Handle(detail::output<torchfea_handle_reference_point_definition *>(
                  torchfea_create_ReferencePointDefinition, p_node.get()))
        {
        }

        /// Copies the initial position [3].
        /// @return Node tensor.
        [[nodiscard]] Tensor get_node() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_ReferencePointDefinition_get_node,
                                                                   this->get()));
        }
    };

    /// Fixed components of a node set or reference point.
    class BoundaryDefinition
        : public detail::Handle<torchfea_handle_boundary_definition, torchfea_destroy_BoundaryDefinition>
    {
    public:
        using Handle::Handle;

        /// Defines the targets and topology of BoundaryCondition.
        /// @param[in] p_instance_name Required instance name.
        /// @param[in] p_node_set_name Required node set name.
        /// @param[in] p_components Fixed components in [0,2]. Copied on input, nullptr only for an empty list.
        /// @return An owned BoundaryDefinition handle.
        [[nodiscard]] static BoundaryDefinition boundary_condition(const std::string &p_instance_name,
                                                                   const std::string &p_node_set_name,
                                                                   std::span<const std::int64_t> p_components)
        {
            return BoundaryDefinition(detail::output<torchfea_handle_boundary_definition *>(
                torchfea_create_BoundaryConditionDefinition, p_instance_name.c_str(), p_node_set_name.c_str(),
                p_components.data(), p_components.size()));
        }

        /// Defines the targets and topology of BoundaryConditionRp.
        /// @param[in] p_rp_name Required rp name.
        /// @param[in] p_components Fixed components in [0,5]. Copied on input, nullptr only for an empty list.
        /// @return An owned BoundaryDefinition handle.
        [[nodiscard]] static BoundaryDefinition boundary_condition_rp(const std::string &p_rp_name,
                                                                      std::span<const std::int64_t> p_components)
        {
            return BoundaryDefinition(detail::output<torchfea_handle_boundary_definition *>(
                torchfea_create_BoundaryConditionRpDefinition, p_rp_name.c_str(), p_components.data(),
                p_components.size()));
        }

        /// Reports the concrete built-in boundary class for an imported or constructed definition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_type() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_BoundaryDefinition_get_type, this->get()));
        }

        /// Reads instance name from BoundaryConditionDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_boundary_condition_instance_name() const
        {
            return detail::text(detail::output<const char *>(
                torchfea_function_BoundaryConditionDefinition_get_instance_name, this->get()));
        }

        /// Reads node set name from BoundaryConditionDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_boundary_condition_node_set_name() const
        {
            return detail::text(detail::output<const char *>(
                torchfea_function_BoundaryConditionDefinition_get_node_set_name, this->get()));
        }

        /// Reads components from BoundaryConditionDefinition.
        /// @return Boundary condition components tensor.
        [[nodiscard]] Tensor get_boundary_condition_components() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_BoundaryConditionDefinition_get_components, this->get()));
        }

        /// Reads rp name from BoundaryConditionRpDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_boundary_condition_rp_rp_name() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_BoundaryConditionRpDefinition_get_rp_name, this->get()));
        }

        /// Reads components from BoundaryConditionRpDefinition.
        /// @return Boundary condition rp components tensor.
        [[nodiscard]] Tensor get_boundary_condition_rp_components() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_BoundaryConditionRpDefinition_get_components, this->get()));
        }
    };

    /// Kinematic coupling between a node set and a reference point.
    class ConstraintDefinition
        : public detail::Handle<torchfea_handle_constraint_definition, torchfea_destroy_ConstraintDefinition>
    {
    public:
        using Handle::Handle;

        /// Defines the targets and topology of Couple.
        /// @param[in] p_instance_name Required instance name.
        /// @param[in] p_node_set_name Required node set name.
        /// @param[in] p_rp_name Required rp name.
        /// @return An owned ConstraintDefinition handle.
        [[nodiscard]] static ConstraintDefinition couple(const std::string &p_instance_name,
                                                         const std::string &p_node_set_name,
                                                         const std::string &p_rp_name)
        {
            return ConstraintDefinition(detail::output<torchfea_handle_constraint_definition *>(
                torchfea_create_CoupleDefinition, p_instance_name.c_str(), p_node_set_name.c_str(), p_rp_name.c_str()));
        }

        /// Reads instance name from CoupleDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_instance_name() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_CoupleDefinition_get_instance_name, this->get()));
        }

        /// Reads node set name from CoupleDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_node_set_name() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_CoupleDefinition_get_node_set_name, this->get()));
        }

        /// Reads rp name from CoupleDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_rp_name() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_CoupleDefinition_get_rp_name, this->get()));
        }
    };
}
