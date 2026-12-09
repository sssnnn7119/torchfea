#pragma once
#include "cad/operations.h"
#include <optional>
#include <variant>

namespace torchfea
{
    class Part;
    struct CADPreview;
    /// Named CAD entity to resolve after volume meshing.
    class CADSetDefinition : public Serializable
    {
      public:
        static constexpr auto m_archive_name = archive_name(Serializable::m_archive_name, "CADSetDefinition");
        /// Creates selection p_name of p_kind addressed by p_selector.
        CADSetDefinition(std::string p_name, std::string p_kind, std::string p_selector);
        std::string m_name; ///< Name of the resulting finite-element set.
        std::string m_kind; ///< Node, element or surface.
        std::string m_selector; ///< Stable CAD entity selector.
      protected:
        c10::impl::GenericDict attribute_values() const override;
    };

    /// Ordered feature history and set definitions for one CAD part.
    class CADHistory : public Serializable
    {
      public:
        static constexpr auto m_archive_name = archive_name(Serializable::m_archive_name, "CADHistory");
        /// Appends p_operation, checking identifier uniqueness.
        std::shared_ptr<CADOperation> add(std::shared_ptr<CADOperation> p_operation);
        /// Adds a Box feature and assigns its next available identifier.
        /// @param[in] p_x Feature parameter x.
        /// @param[in] p_y Feature parameter y.
        /// @param[in] p_z Feature parameter z.
        /// @param[in] p_dx Feature parameter dx.
        /// @param[in] p_dy Feature parameter dy.
        /// @param[in] p_dz Feature parameter dz.
        std::shared_ptr<Box> add_box(double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_dx = 20.0, double p_dy = 10.0, double p_dz = 5.0);
        /// Adds a Wedge feature and assigns its next available identifier.
        /// @param[in] p_x Feature parameter x.
        /// @param[in] p_y Feature parameter y.
        /// @param[in] p_z Feature parameter z.
        /// @param[in] p_dx Feature parameter dx.
        /// @param[in] p_dy Feature parameter dy.
        /// @param[in] p_dz Feature parameter dz.
        /// @param[in] p_ltx Feature parameter ltx.
        std::shared_ptr<Wedge> add_wedge(double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_dx = 20.0, double p_dy = 10.0, double p_dz = 5.0, double p_ltx = 0.0);
        /// Adds a Cylinder feature and assigns its next available identifier.
        /// @param[in] p_x Feature parameter x.
        /// @param[in] p_y Feature parameter y.
        /// @param[in] p_z Feature parameter z.
        /// @param[in] p_dx Feature parameter dx.
        /// @param[in] p_dy Feature parameter dy.
        /// @param[in] p_dz Feature parameter dz.
        /// @param[in] p_radius Feature parameter radius.
        std::shared_ptr<Cylinder> add_cylinder(double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_dx = 0.0, double p_dy = 0.0, double p_dz = 20.0, double p_radius = 5.0);
        /// Adds a Sphere feature and assigns its next available identifier.
        /// @param[in] p_x Feature parameter x.
        /// @param[in] p_y Feature parameter y.
        /// @param[in] p_z Feature parameter z.
        /// @param[in] p_radius Feature parameter radius.
        std::shared_ptr<Sphere> add_sphere(double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_radius = 5.0);
        /// Adds a Cone feature and assigns its next available identifier.
        /// @param[in] p_x Feature parameter x.
        /// @param[in] p_y Feature parameter y.
        /// @param[in] p_z Feature parameter z.
        /// @param[in] p_dx Feature parameter dx.
        /// @param[in] p_dy Feature parameter dy.
        /// @param[in] p_dz Feature parameter dz.
        /// @param[in] p_radius1 Feature parameter radius1.
        /// @param[in] p_radius2 Feature parameter radius2.
        std::shared_ptr<Cone> add_cone(double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_dx = 0.0, double p_dy = 0.0, double p_dz = 20.0, double p_radius1 = 5.0, double p_radius2 = 1.0);
        /// Adds a Torus feature and assigns its next available identifier.
        /// @param[in] p_x Feature parameter x.
        /// @param[in] p_y Feature parameter y.
        /// @param[in] p_z Feature parameter z.
        /// @param[in] p_major_radius Feature parameter major_radius.
        /// @param[in] p_minor_radius Feature parameter minor_radius.
        std::shared_ptr<Torus> add_torus(double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_major_radius = 8.0, double p_minor_radius = 2.0);
        /// Adds a Fuse feature and assigns its next available identifier.
        /// @param[in] p_object_id Feature parameter object_id.
        /// @param[in] p_tool_id Feature parameter tool_id.
        std::shared_ptr<Fuse> fuse(const std::string &p_object_id, const std::string &p_tool_id);
        /// Adds a Cut feature and assigns its next available identifier.
        /// @param[in] p_object_id Feature parameter object_id.
        /// @param[in] p_tool_id Feature parameter tool_id.
        std::shared_ptr<Cut> cut(const std::string &p_object_id, const std::string &p_tool_id);
        /// Adds a Intersect feature and assigns its next available identifier.
        /// @param[in] p_object_id Feature parameter object_id.
        /// @param[in] p_tool_id Feature parameter tool_id.
        std::shared_ptr<Intersect> intersect(const std::string &p_object_id, const std::string &p_tool_id);
        /// Adds a Fragment feature and assigns its next available identifier.
        /// @param[in] p_object_id Feature parameter object_id.
        /// @param[in] p_tool_id Feature parameter tool_id.
        std::shared_ptr<Fragment> fragment(const std::string &p_object_id, const std::string &p_tool_id);
        /// Adds a Translate feature and assigns its next available identifier.
        /// @param[in] p_input_id Feature parameter input_id.
        /// @param[in] p_dx Feature parameter dx.
        /// @param[in] p_dy Feature parameter dy.
        /// @param[in] p_dz Feature parameter dz.
        std::shared_ptr<Translate> translate(const std::string &p_input_id, double p_dx = 5.0, double p_dy = 0.0, double p_dz = 0.0);
        /// Adds a Rotate feature and assigns its next available identifier.
        /// @param[in] p_input_id Feature parameter input_id.
        /// @param[in] p_x Feature parameter x.
        /// @param[in] p_y Feature parameter y.
        /// @param[in] p_z Feature parameter z.
        /// @param[in] p_ax Feature parameter ax.
        /// @param[in] p_ay Feature parameter ay.
        /// @param[in] p_az Feature parameter az.
        /// @param[in] p_angle Feature parameter angle.
        std::shared_ptr<Rotate> rotate(const std::string &p_input_id, double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_ax = 0.0, double p_ay = 0.0, double p_az = 1.0, double p_angle = 1.5707963267948966);
        /// Adds a Dilate feature and assigns its next available identifier.
        /// @param[in] p_input_id Feature parameter input_id.
        /// @param[in] p_x Feature parameter x.
        /// @param[in] p_y Feature parameter y.
        /// @param[in] p_z Feature parameter z.
        /// @param[in] p_sx Feature parameter sx.
        /// @param[in] p_sy Feature parameter sy.
        /// @param[in] p_sz Feature parameter sz.
        std::shared_ptr<Dilate> dilate(const std::string &p_input_id, double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_sx = 1.0, double p_sy = 1.0, double p_sz = 1.0);
        /// Adds a Mirror feature and assigns its next available identifier.
        /// @param[in] p_input_id Feature parameter input_id.
        /// @param[in] p_a Feature parameter a.
        /// @param[in] p_b Feature parameter b.
        /// @param[in] p_c Feature parameter c.
        /// @param[in] p_d Feature parameter d.
        std::shared_ptr<Mirror> mirror(const std::string &p_input_id, double p_a = 1.0, double p_b = 0.0, double p_c = 0.0, double p_d = 0.0);
        /// Adds the contents of p_path as a new embedded STEP feature.
        std::shared_ptr<StepImport> import_step(const std::filesystem::path &p_path);
        /// Returns live feature identifiers in history order.
        std::vector<std::string> final_feature_ids() const;
        /// Registers p_selection, rejecting duplicate names within its kind.
        CADSetDefinition add_set(const CADSetDefinition &p_selection);
        /// Creates or replaces p_name of p_kind using p_selector.
        CADSetDefinition set_set(const std::string &p_name, const std::string &p_kind, const std::string &p_selector);
        /// Removes the selection named p_name of p_kind.
        void remove_set(const std::string &p_name, const std::string &p_kind);
        /// Triangulates the final boundary representation for display.
        CADPreview preview() const;
        /// Generates a C3D4 analysis part with element size p_mesh_size.
        std::shared_ptr<Part> mesh(double p_mesh_size);
        std::vector<std::shared_ptr<CADOperation>> m_operations; ///< Features in replay order.
        std::vector<CADSetDefinition> m_sets; ///< Editable CAD selections.
        std::optional<double> m_mesh_size; ///< Last successful mesh size.
        std::string m_exterior_surface = "extern"; ///< Exterior surface set name.
      protected:
        c10::impl::GenericDict attribute_values() const override;
      private:
        std::string next_id(const std::string &p_type) const;
    };

    /// Named CAD histories owned by an FEA controller.
    class CADModel : public Serializable
    {
      public:
        static constexpr auto m_archive_name = archive_name(Serializable::m_archive_name, "CADModel");
        /// Adds p_history under the unique part name p_name.
        std::shared_ptr<CADHistory> add_part(const std::string &p_name, std::shared_ptr<CADHistory> p_history = {});
        /// Assigns p_history to p_name.
        std::shared_ptr<CADHistory> set_part(const std::string &p_name, std::shared_ptr<CADHistory> p_history);
        /// Retrieves the history registered under p_name.
        std::shared_ptr<CADHistory> get_part(const std::string &p_name) const;
        /// Removes p_name from the model.
        void delete_part(const std::string &p_name);
        /// Meshes p_name at p_mesh_size or the previously selected size.
        std::shared_ptr<Part> mesh_part(const std::string &p_name, std::optional<double> p_mesh_size = {});
        /// Previews the named history p_name.
        CADPreview preview_part(const std::string &p_name) const;
        /// Imports p_path into the named history p_name.
        std::shared_ptr<StepImport> import_step(const std::string &p_name, const std::filesystem::path &p_path);
        std::map<std::string, std::shared_ptr<CADHistory>> m_parts; ///< Histories indexed by part name.
        std::optional<double> m_mesh_size; ///< Default volume mesh size.
      protected:
        c10::impl::GenericDict attribute_values() const override;
    };
}
