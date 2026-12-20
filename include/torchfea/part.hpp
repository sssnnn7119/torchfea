#pragma once

#include "materials.hpp"

namespace torchfea::api
{
    /// Solid element block with named materials and additional energies.
    class ElementDefinition
        : public detail::Handle<torchfea_handle_element_definition, torchfea_destroy_ElementDefinition>
    {
    public:
        using Handle::Handle;

        /// Defines a C3D4 block with copied connectivity and a shared material.
        /// @param[in] p_connectivity Required row-major zero-based node indices [count,4].
        /// @return An owned ElementDefinition handle.
        [[nodiscard]] static ElementDefinition c3d4(std::span<const std::int64_t> p_connectivity)
        {
            return ElementDefinition(detail::output<torchfea_handle_element_definition *>(
                torchfea_create_C3D4Definition, p_connectivity.data(), p_connectivity.size(), nullptr));
        }

        /// Defines a C3D4 block with copied connectivity and a shared material.
        /// @param[in] p_connectivity Required row-major zero-based node indices [count,4].
        /// @param[in] p_material Initial material for the block.
        /// @return An owned ElementDefinition handle.
        [[nodiscard]] static ElementDefinition c3d4(std::span<const std::int64_t> p_connectivity,
                                                    const MaterialDefinition &p_material)
        {
            return ElementDefinition(detail::output<torchfea_handle_element_definition *>(
                torchfea_create_C3D4Definition, p_connectivity.data(), p_connectivity.size(), p_material.get()));
        }

        /// Defines a C3D6 block with copied connectivity and a shared material.
        /// @param[in] p_connectivity Required row-major zero-based node indices [count,6].
        /// @return An owned ElementDefinition handle.
        [[nodiscard]] static ElementDefinition c3d6(std::span<const std::int64_t> p_connectivity)
        {
            return ElementDefinition(detail::output<torchfea_handle_element_definition *>(
                torchfea_create_C3D6Definition, p_connectivity.data(), p_connectivity.size(), nullptr));
        }

        /// Defines a C3D6 block with copied connectivity and a shared material.
        /// @param[in] p_connectivity Required row-major zero-based node indices [count,6].
        /// @param[in] p_material Initial material for the block.
        /// @return An owned ElementDefinition handle.
        [[nodiscard]] static ElementDefinition c3d6(std::span<const std::int64_t> p_connectivity,
                                                    const MaterialDefinition &p_material)
        {
            return ElementDefinition(detail::output<torchfea_handle_element_definition *>(
                torchfea_create_C3D6Definition, p_connectivity.data(), p_connectivity.size(), p_material.get()));
        }

        /// Defines a C3D8 block with copied connectivity and a shared material.
        /// @param[in] p_connectivity Required row-major zero-based node indices [count,8].
        /// @return An owned ElementDefinition handle.
        [[nodiscard]] static ElementDefinition c3d8(std::span<const std::int64_t> p_connectivity)
        {
            return ElementDefinition(detail::output<torchfea_handle_element_definition *>(
                torchfea_create_C3D8Definition, p_connectivity.data(), p_connectivity.size(), nullptr));
        }

        /// Defines a C3D8 block with copied connectivity and a shared material.
        /// @param[in] p_connectivity Required row-major zero-based node indices [count,8].
        /// @param[in] p_material Initial material for the block.
        /// @return An owned ElementDefinition handle.
        [[nodiscard]] static ElementDefinition c3d8(std::span<const std::int64_t> p_connectivity,
                                                    const MaterialDefinition &p_material)
        {
            return ElementDefinition(detail::output<torchfea_handle_element_definition *>(
                torchfea_create_C3D8Definition, p_connectivity.data(), p_connectivity.size(), p_material.get()));
        }

        /// Defines a C3D10 block with copied connectivity and a shared material.
        /// @param[in] p_connectivity Required row-major zero-based node indices [count,10].
        /// @return An owned ElementDefinition handle.
        [[nodiscard]] static ElementDefinition c3d10(std::span<const std::int64_t> p_connectivity)
        {
            return ElementDefinition(detail::output<torchfea_handle_element_definition *>(
                torchfea_create_C3D10Definition, p_connectivity.data(), p_connectivity.size(), nullptr));
        }

        /// Defines a C3D10 block with copied connectivity and a shared material.
        /// @param[in] p_connectivity Required row-major zero-based node indices [count,10].
        /// @param[in] p_material Initial material for the block.
        /// @return An owned ElementDefinition handle.
        [[nodiscard]] static ElementDefinition c3d10(std::span<const std::int64_t> p_connectivity,
                                                     const MaterialDefinition &p_material)
        {
            return ElementDefinition(detail::output<torchfea_handle_element_definition *>(
                torchfea_create_C3D10Definition, p_connectivity.data(), p_connectivity.size(), p_material.get()));
        }

        /// Defines a C3D15 block with copied connectivity and a shared material.
        /// @param[in] p_connectivity Required row-major zero-based node indices [count,15].
        /// @return An owned ElementDefinition handle.
        [[nodiscard]] static ElementDefinition c3d15(std::span<const std::int64_t> p_connectivity)
        {
            return ElementDefinition(detail::output<torchfea_handle_element_definition *>(
                torchfea_create_C3D15Definition, p_connectivity.data(), p_connectivity.size(), nullptr));
        }

        /// Defines a C3D15 block with copied connectivity and a shared material.
        /// @param[in] p_connectivity Required row-major zero-based node indices [count,15].
        /// @param[in] p_material Initial material for the block.
        /// @return An owned ElementDefinition handle.
        [[nodiscard]] static ElementDefinition c3d15(std::span<const std::int64_t> p_connectivity,
                                                     const MaterialDefinition &p_material)
        {
            return ElementDefinition(detail::output<torchfea_handle_element_definition *>(
                torchfea_create_C3D15Definition, p_connectivity.data(), p_connectivity.size(), p_material.get()));
        }

        /// Defines a C3D20 block with copied connectivity and a shared material.
        /// @param[in] p_connectivity Required row-major zero-based node indices [count,20].
        /// @return An owned ElementDefinition handle.
        [[nodiscard]] static ElementDefinition c3d20(std::span<const std::int64_t> p_connectivity)
        {
            return ElementDefinition(detail::output<torchfea_handle_element_definition *>(
                torchfea_create_C3D20Definition, p_connectivity.data(), p_connectivity.size(), nullptr));
        }

        /// Defines a C3D20 block with copied connectivity and a shared material.
        /// @param[in] p_connectivity Required row-major zero-based node indices [count,20].
        /// @param[in] p_material Initial material for the block.
        /// @return An owned ElementDefinition handle.
        [[nodiscard]] static ElementDefinition c3d20(std::span<const std::int64_t> p_connectivity,
                                                     const MaterialDefinition &p_material)
        {
            return ElementDefinition(detail::output<torchfea_handle_element_definition *>(
                torchfea_create_C3D20Definition, p_connectivity.data(), p_connectivity.size(), p_material.get()));
        }

        /// Copies zero-based int64 connectivity [element,node].
        /// @return Connectivity tensor.
        [[nodiscard]] Tensor get_connectivity() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_ElementDefinition_get_connectivity,
                                                                   this->get()));
        }

        /// Retains the assigned material independently of the element.
        /// @param[in] p_name Material name.
        /// @return An owned MaterialDefinition handle.
        [[nodiscard]] MaterialDefinition get_material(const std::string &p_name) const
        {
            return MaterialDefinition(detail::output<torchfea_handle_material_definition *>(
                torchfea_function_ElementDefinition_get_material, this->get(), p_name.c_str()));
        }

        /// Reports the concrete built-in element class for an imported or constructed definition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_type() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_ElementDefinition_get_type, this->get()));
        }

        /// Assign a named material to all elements in the block.
        /// @param[in] p_material Live material definition handle.
        /// @param[in] p_name Material name in this block.
        void add_material(const MaterialDefinition &p_material, const std::string &p_name)
        {
            detail::check(torchfea_function_ElementDefinition_add_material(this->get(), p_material.get(),
                                                                           p_name.c_str(), 0, nullptr, 0));
        }

        /// Assign a named material to the selected rows.
        /// @param[in] p_material Live material definition handle.
        /// @param[in] p_name Material name in this block.
        /// @param[in] p_rows Zero-based local element rows.
        void add_material(const MaterialDefinition &p_material, const std::string &p_name,
                          std::span<const std::int64_t> p_rows)
        {
            detail::check(torchfea_function_ElementDefinition_add_material(
                this->get(), p_material.get(), p_name.c_str(), 1, p_rows.data(), p_rows.size()));
        }

        /// Counts all material assignments.
        /// @return Number of entries.
        [[nodiscard]] std::size_t get_material_count() const
        {
            return detail::output<std::size_t>(torchfea_function_ElementDefinition_get_material_count, this->get());
        }

        /// Reads a material name.
        /// @param[in] p_index Zero-based entry index.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_material_name(std::size_t p_index) const
        {
            return detail::text(detail::output<const char *>(torchfea_function_ElementDefinition_get_material_name,
                                                             this->get(), p_index));
        }

        /// Reads a region, returning nullptr for a whole-block material.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return Owned tensor on success.
        [[nodiscard]] Tensor get_material_indices(const std::string &p_name) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_ElementDefinition_get_material_indices, this->get(), p_name.c_str()));
        }

        /// Attach a named material-independent energy.
        /// @param[in] p_energy Energy retained by the block.
        /// @param[in] p_name Nonempty energy name within the block.
        void add_energy(const ElementEnergyDefinition &p_energy, const std::string &p_name)
        {
            detail::check(
                torchfea_function_Element3DDefinition_add_energy(this->get(), p_energy.get(), p_name.c_str()));
        }

        /// Remove a named energy from an editable block.
        /// @param[in] p_name Nonempty energy name within the block.
        void delete_energy(const std::string &p_name)
        {
            detail::check(torchfea_function_Element3DDefinition_delete_energy(this->get(), p_name.c_str()));
        }

        /// Read the energy count of a solid block.
        /// @return Number of energy terms.
        [[nodiscard]] std::size_t get_energy_count() const
        {
            return detail::output<std::size_t>(torchfea_function_Element3DDefinition_get_energy_count, this->get());
        }

        /// Read the energy name of a solid block.
        /// @param[in] p_index Zero-based index in name order.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_energy_name(std::size_t p_index) const
        {
            return detail::text(detail::output<const char *>(torchfea_function_Element3DDefinition_get_energy_name,
                                                             this->get(), p_index));
        }

        /// Read the energy definition of a solid block.
        /// @param[in] p_name Nonempty energy name within the block.
        /// @return An owned ElementEnergyDefinition handle.
        [[nodiscard]] ElementEnergyDefinition get_energy(const std::string &p_name) const
        {
            return ElementEnergyDefinition(detail::output<torchfea_handle_element_energy_definition *>(
                torchfea_function_Element3DDefinition_get_energy, this->get(), p_name.c_str()));
        }
    };

    /// Ordered element groups and their local face numbers.
    class SurfaceDefinition
        : public detail::Handle<torchfea_handle_surface_definition, torchfea_destroy_SurfaceDefinition>
    {
    public:
        using Handle::Handle;

        /// Creates an empty face selection.
        explicit SurfaceDefinition()
            : Handle(detail::output<torchfea_handle_surface_definition *>(torchfea_create_SurfaceDefinition))
        {
        }

        /// Appends a group of local faces.
        /// @param[in] p_block Name of the element block.
        /// @param[in] p_rows Zero-based local element rows.
        /// @param[in] p_face Zero-based local face number.
        void add_group(const std::string &p_block, std::span<const std::int64_t> p_rows, std::int64_t p_face)
        {
            detail::check(torchfea_function_SurfaceDefinition_add_group(this->get(), p_block.c_str(), p_rows.data(),
                                                                        p_rows.size(), p_face));
        }

        /// Counts face groups.
        /// @return Number of entries.
        [[nodiscard]] std::size_t get_group_count() const
        {
            return detail::output<std::size_t>(torchfea_function_SurfaceDefinition_get_group_count, this->get());
        }

        /// Reads the selected block name.
        /// @param[in] p_index Zero-based entry index.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_element_name(std::size_t p_index) const
        {
            return detail::text(detail::output<const char *>(torchfea_function_SurfaceDefinition_get_element_name,
                                                             this->get(), p_index));
        }

        /// Reads the selected local rows.
        /// @param[in] p_index Zero-based entry index.
        /// @return Owned tensor on success.
        [[nodiscard]] Tensor get_indices(std::size_t p_index) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_SurfaceDefinition_get_indices,
                                                                   this->get(), p_index));
        }

        /// Reads the local face number.
        /// @param[in] p_index Zero-based entry index.
        /// @return Zero-based face.
        [[nodiscard]] std::int64_t get_face(std::size_t p_index) const
        {
            return detail::output<std::int64_t>(torchfea_function_SurfaceDefinition_get_face, this->get(), p_index);
        }
    };

    /// Part geometry, elements, node sets and surface groups.
    class PartDefinition : public detail::Handle<torchfea_handle_part_definition, torchfea_destroy_PartDefinition>
    {
    public:
        using Handle::Handle;

        /// Defines a source mesh without changing its input nodes.
        /// @param[in] p_nodes Floating source coordinates [node,3], before order elevation.
        /// @param[in] p_order One preserves the source mesh. Values above one promote linear solids to quadratic
        /// order.
        explicit PartDefinition(const Tensor &p_nodes, std::uint8_t p_order = 1)
            : Handle(detail::output<torchfea_handle_part_definition *>(torchfea_create_PartDefinition, p_nodes.get(),
                                                                       p_order))
        {
        }

        /// Replaces the source coordinates before assembly construction.
        /// @param[in] p_nodes Floating source coordinates [node,3], before order elevation.
        void set_parameters(const Tensor &p_nodes)
        {
            detail::check(torchfea_function_PartDefinition_set_parameters(this->get(), p_nodes.get()));
        }

        /// Copies the original source coordinates [node,3].
        /// @return Nodes tensor.
        [[nodiscard]] Tensor get_nodes() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_PartDefinition_get_nodes, this->get()));
        }

        /// Selects the component element order.
        /// @param[in] p_order One preserves the source mesh. Values above one promote linear solids to quadratic
        /// order.
        void set_order(std::uint8_t p_order)
        {
            detail::check(torchfea_function_PartDefinition_set_order(this->get(), p_order));
        }

        /// Reads the requested component element order.
        /// @return Order.
        [[nodiscard]] std::uint8_t get_order() const
        {
            return detail::output<std::uint8_t>(torchfea_function_PartDefinition_get_order, this->get());
        }

        /// Adds or replaces a named solid block. The part retains the block.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @param[in] p_element Required live element definition handle.
        void set_element(const std::string &p_name, const ElementDefinition &p_element)
        {
            detail::check(torchfea_function_PartDefinition_set_element(this->get(), p_name.c_str(), p_element.get()));
        }

        /// Adds or replaces a named node set.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @param[in] p_members Zero-based node indices. Copied on input, nullptr only for an empty list.
        void set_node_set(const std::string &p_name, std::span<const std::int64_t> p_members)
        {
            detail::check(torchfea_function_PartDefinition_set_node_set(this->get(), p_name.c_str(), p_members.data(),
                                                                        p_members.size()));
        }

        /// Reads the named node set as int64 entries.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return Node set tensor.
        [[nodiscard]] Tensor get_node_set(const std::string &p_name) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_PartDefinition_get_node_set,
                                                                   this->get(), p_name.c_str()));
        }

        /// Counts registered element entries.
        /// @return Element count.
        [[nodiscard]] std::size_t get_element_count() const
        {
            return detail::output<std::size_t>(torchfea_function_PartDefinition_get_element_count, this->get());
        }

        /// Reads a registered element name.
        /// @param[in] p_index Zero-based index in map order.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_element_name(std::size_t p_index) const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_PartDefinition_get_element_name, this->get(), p_index));
        }

        /// Counts registered node set entries.
        /// @return Node set count.
        [[nodiscard]] std::size_t get_node_set_count() const
        {
            return detail::output<std::size_t>(torchfea_function_PartDefinition_get_node_set_count, this->get());
        }

        /// Reads a registered node set name.
        /// @param[in] p_index Zero-based index in map order.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_node_set_name(std::size_t p_index) const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_PartDefinition_get_node_set_name, this->get(), p_index));
        }

        /// Counts registered surface entries.
        /// @return Surface count.
        [[nodiscard]] std::size_t get_surface_count() const
        {
            return detail::output<std::size_t>(torchfea_function_PartDefinition_get_surface_count, this->get());
        }

        /// Reads a registered surface name.
        /// @param[in] p_index Zero-based index in map order.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_surface_name(std::size_t p_index) const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_PartDefinition_get_surface_name, this->get(), p_index));
        }

        /// Retains an immutable element block independently of the part.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return An owned ElementDefinition handle.
        [[nodiscard]] ElementDefinition get_element(const std::string &p_name) const
        {
            return ElementDefinition(detail::output<torchfea_handle_element_definition *>(
                torchfea_function_PartDefinition_get_element, this->get(), p_name.c_str()));
        }

        /// Stores an independent surface selection.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @param[in] p_surface Live surface definition handle.
        void set_surface(const std::string &p_name, const SurfaceDefinition &p_surface)
        {
            detail::check(torchfea_function_PartDefinition_set_surface(this->get(), p_name.c_str(), p_surface.get()));
        }

        /// Copies a named surface selection.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return An owned SurfaceDefinition handle.
        [[nodiscard]] SurfaceDefinition get_surface(const std::string &p_name) const
        {
            return SurfaceDefinition(detail::output<torchfea_handle_surface_definition *>(
                torchfea_function_PartDefinition_get_surface, this->get(), p_name.c_str()));
        }

        /// Removes a named block from future part builds.
        /// @param[in] p_name Registered block name.
        void delete_element(const std::string &p_name)
        {
            detail::check(torchfea_function_PartDefinition_delete_element(this->get(), p_name.c_str()));
        }

        /// Removes a named node set from future part builds.
        /// @param[in] p_name Registered node set name.
        void delete_node_set(const std::string &p_name)
        {
            detail::check(torchfea_function_PartDefinition_delete_node_set(this->get(), p_name.c_str()));
        }

        /// Removes a named surface from future part builds.
        /// @param[in] p_name Registered surface name.
        void delete_surface(const std::string &p_name)
        {
            detail::check(torchfea_function_PartDefinition_delete_surface(this->get(), p_name.c_str()));
        }
    };
}
