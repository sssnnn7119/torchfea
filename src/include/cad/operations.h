#pragma once

#include "interfaces.h"
#include <filesystem>

class TopoDS_Shape;

namespace torchfea
{
    class OCCBuilder;
    /// CADOperation feature in the ordered CAD history.
    class CADOperation : public Serializable
    {
      public:
        static constexpr auto m_archive_name = archive_name(Serializable::m_archive_name, "CADOperation");
        /// Constructs a feature with the unique identifier p_id.
        explicit CADOperation(const std::string &p_id);
        /// Returns identifiers of features consumed during replay.
        virtual std::vector<std::string> input_ids() const { return {}; }
        /// Builds this feature from the live shapes in p_context.
        virtual TopoDS_Shape apply_occ(const OCCBuilder &p_context) const = 0;
        /// Unique feature identifier.
        std::string m_id;
      protected:
        c10::impl::GenericDict attribute_values() const override;
    };

    /// PrimitiveOperation feature in the ordered CAD history.
    class PrimitiveOperation : public CADOperation
    {
      public:
        static constexpr auto m_archive_name = archive_name(CADOperation::m_archive_name, "PrimitiveOperation");
        using CADOperation::CADOperation;
    };

    /// Box feature in the ordered CAD history.
    class Box : public PrimitiveOperation
    {
      public:
        static constexpr auto m_archive_name = archive_name(PrimitiveOperation::m_archive_name, "Box");
        /// Creates a feature with the specified history inputs and parameters.
        /// @param[in] p_id Unique operation identifier.
        /// @param[in] p_x Geometric parameter x.
        /// @param[in] p_y Geometric parameter y.
        /// @param[in] p_z Geometric parameter z.
        /// @param[in] p_dx Geometric parameter dx.
        /// @param[in] p_dy Geometric parameter dy.
        /// @param[in] p_dz Geometric parameter dz.
        Box(const std::string &p_id, double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_dx = 20.0, double p_dy = 10.0, double p_dz = 5.0);
        TopoDS_Shape apply_occ(const OCCBuilder &p_context) const override;
        /// x parameter retained by the history.
        double m_x;
        /// y parameter retained by the history.
        double m_y;
        /// z parameter retained by the history.
        double m_z;
        /// dx parameter retained by the history.
        double m_dx;
        /// dy parameter retained by the history.
        double m_dy;
        /// dz parameter retained by the history.
        double m_dz;
      protected:
        c10::impl::GenericDict attribute_values() const override;
    };

    /// Wedge feature in the ordered CAD history.
    class Wedge : public PrimitiveOperation
    {
      public:
        static constexpr auto m_archive_name = archive_name(PrimitiveOperation::m_archive_name, "Wedge");
        /// Creates a feature with the specified history inputs and parameters.
        /// @param[in] p_id Unique operation identifier.
        /// @param[in] p_x Geometric parameter x.
        /// @param[in] p_y Geometric parameter y.
        /// @param[in] p_z Geometric parameter z.
        /// @param[in] p_dx Geometric parameter dx.
        /// @param[in] p_dy Geometric parameter dy.
        /// @param[in] p_dz Geometric parameter dz.
        /// @param[in] p_ltx Geometric parameter ltx.
        Wedge(const std::string &p_id, double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_dx = 20.0, double p_dy = 10.0, double p_dz = 5.0, double p_ltx = 0.0);
        TopoDS_Shape apply_occ(const OCCBuilder &p_context) const override;
        /// x parameter retained by the history.
        double m_x;
        /// y parameter retained by the history.
        double m_y;
        /// z parameter retained by the history.
        double m_z;
        /// dx parameter retained by the history.
        double m_dx;
        /// dy parameter retained by the history.
        double m_dy;
        /// dz parameter retained by the history.
        double m_dz;
        /// ltx parameter retained by the history.
        double m_ltx;
      protected:
        c10::impl::GenericDict attribute_values() const override;
    };

    /// Cylinder feature in the ordered CAD history.
    class Cylinder : public PrimitiveOperation
    {
      public:
        static constexpr auto m_archive_name = archive_name(PrimitiveOperation::m_archive_name, "Cylinder");
        /// Creates a feature with the specified history inputs and parameters.
        /// @param[in] p_id Unique operation identifier.
        /// @param[in] p_x Geometric parameter x.
        /// @param[in] p_y Geometric parameter y.
        /// @param[in] p_z Geometric parameter z.
        /// @param[in] p_dx Geometric parameter dx.
        /// @param[in] p_dy Geometric parameter dy.
        /// @param[in] p_dz Geometric parameter dz.
        /// @param[in] p_radius Geometric parameter radius.
        Cylinder(const std::string &p_id, double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_dx = 0.0, double p_dy = 0.0, double p_dz = 20.0, double p_radius = 5.0);
        TopoDS_Shape apply_occ(const OCCBuilder &p_context) const override;
        /// x parameter retained by the history.
        double m_x;
        /// y parameter retained by the history.
        double m_y;
        /// z parameter retained by the history.
        double m_z;
        /// dx parameter retained by the history.
        double m_dx;
        /// dy parameter retained by the history.
        double m_dy;
        /// dz parameter retained by the history.
        double m_dz;
        /// radius parameter retained by the history.
        double m_radius;
      protected:
        c10::impl::GenericDict attribute_values() const override;
    };

    /// Sphere feature in the ordered CAD history.
    class Sphere : public PrimitiveOperation
    {
      public:
        static constexpr auto m_archive_name = archive_name(PrimitiveOperation::m_archive_name, "Sphere");
        /// Creates a feature with the specified history inputs and parameters.
        /// @param[in] p_id Unique operation identifier.
        /// @param[in] p_x Geometric parameter x.
        /// @param[in] p_y Geometric parameter y.
        /// @param[in] p_z Geometric parameter z.
        /// @param[in] p_radius Geometric parameter radius.
        Sphere(const std::string &p_id, double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_radius = 5.0);
        TopoDS_Shape apply_occ(const OCCBuilder &p_context) const override;
        /// x parameter retained by the history.
        double m_x;
        /// y parameter retained by the history.
        double m_y;
        /// z parameter retained by the history.
        double m_z;
        /// radius parameter retained by the history.
        double m_radius;
      protected:
        c10::impl::GenericDict attribute_values() const override;
    };

    /// Cone feature in the ordered CAD history.
    class Cone : public PrimitiveOperation
    {
      public:
        static constexpr auto m_archive_name = archive_name(PrimitiveOperation::m_archive_name, "Cone");
        /// Creates a feature with the specified history inputs and parameters.
        /// @param[in] p_id Unique operation identifier.
        /// @param[in] p_x Geometric parameter x.
        /// @param[in] p_y Geometric parameter y.
        /// @param[in] p_z Geometric parameter z.
        /// @param[in] p_dx Geometric parameter dx.
        /// @param[in] p_dy Geometric parameter dy.
        /// @param[in] p_dz Geometric parameter dz.
        /// @param[in] p_radius1 Geometric parameter radius1.
        /// @param[in] p_radius2 Geometric parameter radius2.
        Cone(const std::string &p_id, double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_dx = 0.0, double p_dy = 0.0, double p_dz = 20.0, double p_radius1 = 5.0, double p_radius2 = 1.0);
        TopoDS_Shape apply_occ(const OCCBuilder &p_context) const override;
        /// x parameter retained by the history.
        double m_x;
        /// y parameter retained by the history.
        double m_y;
        /// z parameter retained by the history.
        double m_z;
        /// dx parameter retained by the history.
        double m_dx;
        /// dy parameter retained by the history.
        double m_dy;
        /// dz parameter retained by the history.
        double m_dz;
        /// radius1 parameter retained by the history.
        double m_radius1;
        /// radius2 parameter retained by the history.
        double m_radius2;
      protected:
        c10::impl::GenericDict attribute_values() const override;
    };

    /// Torus feature in the ordered CAD history.
    class Torus : public PrimitiveOperation
    {
      public:
        static constexpr auto m_archive_name = archive_name(PrimitiveOperation::m_archive_name, "Torus");
        /// Creates a feature with the specified history inputs and parameters.
        /// @param[in] p_id Unique operation identifier.
        /// @param[in] p_x Geometric parameter x.
        /// @param[in] p_y Geometric parameter y.
        /// @param[in] p_z Geometric parameter z.
        /// @param[in] p_major_radius Geometric parameter major_radius.
        /// @param[in] p_minor_radius Geometric parameter minor_radius.
        Torus(const std::string &p_id, double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_major_radius = 8.0, double p_minor_radius = 2.0);
        TopoDS_Shape apply_occ(const OCCBuilder &p_context) const override;
        /// x parameter retained by the history.
        double m_x;
        /// y parameter retained by the history.
        double m_y;
        /// z parameter retained by the history.
        double m_z;
        /// major_radius parameter retained by the history.
        double m_major_radius;
        /// minor_radius parameter retained by the history.
        double m_minor_radius;
      protected:
        c10::impl::GenericDict attribute_values() const override;
    };

    /// StepImport feature in the ordered CAD history.
    class StepImport : public PrimitiveOperation
    {
      public:
        static constexpr auto m_archive_name = archive_name(PrimitiveOperation::m_archive_name, "StepImport");
        /// Creates a feature with the specified history inputs and parameters.
        /// @param[in] p_id Unique operation identifier.
        /// @param[in] p_filename Original STEP filename.
        /// @param[in] p_data Base64-encoded STEP file contents.
        StepImport(const std::string &p_id, const std::string &p_filename, const std::string &p_data);
        TopoDS_Shape apply_occ(const OCCBuilder &p_context) const override;
        /// Reads p_path into feature p_id so replay survives deletion of the source.
        static std::shared_ptr<StepImport> from_file(const std::string &p_id, const std::filesystem::path &p_path);
        /// filename parameter retained by the history.
        std::string m_filename;
        /// data parameter retained by the history.
        std::string m_data;
      protected:
        c10::impl::GenericDict attribute_values() const override;
    };

    /// BooleanOperation feature in the ordered CAD history.
    class BooleanOperation : public CADOperation
    {
      public:
        static constexpr auto m_archive_name = archive_name(CADOperation::m_archive_name, "BooleanOperation");
        /// Creates a feature with the specified history inputs and parameters.
        /// @param[in] p_id Unique operation identifier.
        /// @param[in] p_object_id First live Boolean operand.
        /// @param[in] p_tool_id Second live Boolean operand.
        BooleanOperation(const std::string &p_id, const std::string &p_object_id, const std::string &p_tool_id);
        std::vector<std::string> input_ids() const override { return {this->m_object_id, this->m_tool_id}; }
        /// object_id parameter retained by the history.
        std::string m_object_id;
        /// tool_id parameter retained by the history.
        std::string m_tool_id;
      protected:
        c10::impl::GenericDict attribute_values() const override;
    };

    /// Fuse feature in the ordered CAD history.
    class Fuse : public BooleanOperation
    {
      public:
        static constexpr auto m_archive_name = archive_name(BooleanOperation::m_archive_name, "Fuse");
        using BooleanOperation::BooleanOperation;
        TopoDS_Shape apply_occ(const OCCBuilder &p_context) const override;
    };

    /// Cut feature in the ordered CAD history.
    class Cut : public BooleanOperation
    {
      public:
        static constexpr auto m_archive_name = archive_name(BooleanOperation::m_archive_name, "Cut");
        using BooleanOperation::BooleanOperation;
        TopoDS_Shape apply_occ(const OCCBuilder &p_context) const override;
    };

    /// Intersect feature in the ordered CAD history.
    class Intersect : public BooleanOperation
    {
      public:
        static constexpr auto m_archive_name = archive_name(BooleanOperation::m_archive_name, "Intersect");
        using BooleanOperation::BooleanOperation;
        TopoDS_Shape apply_occ(const OCCBuilder &p_context) const override;
    };

    /// Fragment feature in the ordered CAD history.
    class Fragment : public BooleanOperation
    {
      public:
        static constexpr auto m_archive_name = archive_name(BooleanOperation::m_archive_name, "Fragment");
        using BooleanOperation::BooleanOperation;
        TopoDS_Shape apply_occ(const OCCBuilder &p_context) const override;
    };

    /// TransformOperation feature in the ordered CAD history.
    class TransformOperation : public CADOperation
    {
      public:
        static constexpr auto m_archive_name = archive_name(CADOperation::m_archive_name, "TransformOperation");
        /// Creates a feature with the specified history inputs and parameters.
        /// @param[in] p_id Unique operation identifier.
        /// @param[in] p_input_id Live feature to transform.
        TransformOperation(const std::string &p_id, const std::string &p_input_id);
        std::vector<std::string> input_ids() const override { return {this->m_input_id}; }
        /// input_id parameter retained by the history.
        std::string m_input_id;
      protected:
        c10::impl::GenericDict attribute_values() const override;
    };

    /// Translate feature in the ordered CAD history.
    class Translate : public TransformOperation
    {
      public:
        static constexpr auto m_archive_name = archive_name(TransformOperation::m_archive_name, "Translate");
        /// Creates a feature with the specified history inputs and parameters.
        /// @param[in] p_id Unique operation identifier.
        /// @param[in] p_input_id Live feature to transform.
        /// @param[in] p_dx Geometric parameter dx.
        /// @param[in] p_dy Geometric parameter dy.
        /// @param[in] p_dz Geometric parameter dz.
        Translate(const std::string &p_id, const std::string &p_input_id, double p_dx = 5.0, double p_dy = 0.0, double p_dz = 0.0);
        TopoDS_Shape apply_occ(const OCCBuilder &p_context) const override;
        /// dx parameter retained by the history.
        double m_dx;
        /// dy parameter retained by the history.
        double m_dy;
        /// dz parameter retained by the history.
        double m_dz;
      protected:
        c10::impl::GenericDict attribute_values() const override;
    };

    /// Rotate feature in the ordered CAD history.
    class Rotate : public TransformOperation
    {
      public:
        static constexpr auto m_archive_name = archive_name(TransformOperation::m_archive_name, "Rotate");
        /// Creates a feature with the specified history inputs and parameters.
        /// @param[in] p_id Unique operation identifier.
        /// @param[in] p_input_id Live feature to transform.
        /// @param[in] p_x Geometric parameter x.
        /// @param[in] p_y Geometric parameter y.
        /// @param[in] p_z Geometric parameter z.
        /// @param[in] p_ax Geometric parameter ax.
        /// @param[in] p_ay Geometric parameter ay.
        /// @param[in] p_az Geometric parameter az.
        /// @param[in] p_angle Geometric parameter angle.
        Rotate(const std::string &p_id, const std::string &p_input_id, double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_ax = 0.0, double p_ay = 0.0, double p_az = 1.0, double p_angle = 1.5707963267948966);
        TopoDS_Shape apply_occ(const OCCBuilder &p_context) const override;
        /// x parameter retained by the history.
        double m_x;
        /// y parameter retained by the history.
        double m_y;
        /// z parameter retained by the history.
        double m_z;
        /// ax parameter retained by the history.
        double m_ax;
        /// ay parameter retained by the history.
        double m_ay;
        /// az parameter retained by the history.
        double m_az;
        /// angle parameter retained by the history.
        double m_angle;
      protected:
        c10::impl::GenericDict attribute_values() const override;
    };

    /// Dilate feature in the ordered CAD history.
    class Dilate : public TransformOperation
    {
      public:
        static constexpr auto m_archive_name = archive_name(TransformOperation::m_archive_name, "Dilate");
        /// Creates a feature with the specified history inputs and parameters.
        /// @param[in] p_id Unique operation identifier.
        /// @param[in] p_input_id Live feature to transform.
        /// @param[in] p_x Geometric parameter x.
        /// @param[in] p_y Geometric parameter y.
        /// @param[in] p_z Geometric parameter z.
        /// @param[in] p_sx Geometric parameter sx.
        /// @param[in] p_sy Geometric parameter sy.
        /// @param[in] p_sz Geometric parameter sz.
        Dilate(const std::string &p_id, const std::string &p_input_id, double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_sx = 1.0, double p_sy = 1.0, double p_sz = 1.0);
        TopoDS_Shape apply_occ(const OCCBuilder &p_context) const override;
        /// x parameter retained by the history.
        double m_x;
        /// y parameter retained by the history.
        double m_y;
        /// z parameter retained by the history.
        double m_z;
        /// sx parameter retained by the history.
        double m_sx;
        /// sy parameter retained by the history.
        double m_sy;
        /// sz parameter retained by the history.
        double m_sz;
      protected:
        c10::impl::GenericDict attribute_values() const override;
    };

    /// Mirror feature in the ordered CAD history.
    class Mirror : public TransformOperation
    {
      public:
        static constexpr auto m_archive_name = archive_name(TransformOperation::m_archive_name, "Mirror");
        /// Creates a feature with the specified history inputs and parameters.
        /// @param[in] p_id Unique operation identifier.
        /// @param[in] p_input_id Live feature to transform.
        /// @param[in] p_a Geometric parameter a.
        /// @param[in] p_b Geometric parameter b.
        /// @param[in] p_c Geometric parameter c.
        /// @param[in] p_d Geometric parameter d.
        Mirror(const std::string &p_id, const std::string &p_input_id, double p_a = 1.0, double p_b = 0.0, double p_c = 0.0, double p_d = 0.0);
        TopoDS_Shape apply_occ(const OCCBuilder &p_context) const override;
        /// a parameter retained by the history.
        double m_a;
        /// b parameter retained by the history.
        double m_b;
        /// c parameter retained by the history.
        double m_c;
        /// d parameter retained by the history.
        double m_d;
      protected:
        c10::impl::GenericDict attribute_values() const override;
    };

}
