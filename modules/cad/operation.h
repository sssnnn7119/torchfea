#pragma once
#include <string>
#include <utility>
#include <vector>

namespace torchfea::cad
{
    /// Feature record stored by value. All angles are in radians.
    struct CADOperation
    {
        std::string m_type;                ///< OCC operation name.
        std::vector<double> m_values;      ///< Numeric arguments in constructor order.
        std::vector<std::string> m_inputs; ///< Operation identifiers consumed in order.
        std::string m_step;                ///< Embedded STEP contents for StepImport.
        std::string m_id;                  ///< Persistent identifier assigned by the history.

        /// Checks argument counts and geometric preconditions before invoking OCC.
        void validate() const;
    };

    /// Box feature.
    struct Box final : CADOperation
    {
        /// @param[in] p_x Origin coordinate.
        /// @param[in] p_y Origin coordinate.
        /// @param[in] p_z Origin coordinate.
        /// @param[in] p_dx Dx in model units.
        /// @param[in] p_dy Dy in model units.
        /// @param[in] p_dz Dz in model units.
        explicit Box(double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_dx = 20.0, double p_dy = 10.0,
                     double p_dz = 5.0)
            : CADOperation{"Box", {p_x, p_y, p_z, p_dx, p_dy, p_dz}, {}, {}, {}}
        {
        }
    };

    /// Wedge feature.
    struct Wedge final : CADOperation
    {
        /// @param[in] p_x Origin coordinate.
        /// @param[in] p_y Origin coordinate.
        /// @param[in] p_z Origin coordinate.
        /// @param[in] p_dx Dx in model units.
        /// @param[in] p_dy Dy in model units.
        /// @param[in] p_dz Dz in model units.
        /// @param[in] p_ltx Top edge length.
        explicit Wedge(double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_dx = 20.0, double p_dy = 10.0,
                       double p_dz = 5.0, double p_ltx = 0.0)
            : CADOperation{"Wedge", {p_x, p_y, p_z, p_dx, p_dy, p_dz, p_ltx}, {}, {}, {}}
        {
        }
    };

    /// Cylinder feature.
    struct Cylinder final : CADOperation
    {
        /// @param[in] p_x Origin coordinate.
        /// @param[in] p_y Origin coordinate.
        /// @param[in] p_z Origin coordinate.
        /// @param[in] p_dx Axis vector component.
        /// @param[in] p_dy Axis vector component.
        /// @param[in] p_dz Axis vector component.
        /// @param[in] p_radius Radius in model units.
        explicit Cylinder(double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_dx = 0.0, double p_dy = 0.0,
                          double p_dz = 20.0, double p_radius = 5.0)
            : CADOperation{"Cylinder", {p_x, p_y, p_z, p_dx, p_dy, p_dz, p_radius}, {}, {}, {}}
        {
        }
    };

    /// Sphere feature.
    struct Sphere final : CADOperation
    {
        /// @param[in] p_x Origin coordinate.
        /// @param[in] p_y Origin coordinate.
        /// @param[in] p_z Origin coordinate.
        /// @param[in] p_radius Radius in model units.
        explicit Sphere(double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_radius = 5.0)
            : CADOperation{"Sphere", {p_x, p_y, p_z, p_radius}, {}, {}, {}}
        {
        }
    };

    /// Cone feature.
    struct Cone final : CADOperation
    {
        /// @param[in] p_x Origin coordinate.
        /// @param[in] p_y Origin coordinate.
        /// @param[in] p_z Origin coordinate.
        /// @param[in] p_dx Axis vector component.
        /// @param[in] p_dy Axis vector component.
        /// @param[in] p_dz Axis vector component.
        /// @param[in] p_radius1 Radius1 in model units.
        /// @param[in] p_radius2 Radius2 in model units.
        explicit Cone(double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_dx = 0.0, double p_dy = 0.0,
                      double p_dz = 20.0, double p_radius1 = 5.0, double p_radius2 = 1.0)
            : CADOperation{"Cone", {p_x, p_y, p_z, p_dx, p_dy, p_dz, p_radius1, p_radius2}, {}, {}, {}}
        {
        }
    };

    /// Torus feature.
    struct Torus final : CADOperation
    {
        /// @param[in] p_x Origin coordinate.
        /// @param[in] p_y Origin coordinate.
        /// @param[in] p_z Origin coordinate.
        /// @param[in] p_major_radius Major radius in model units.
        /// @param[in] p_minor_radius Minor radius in model units.
        explicit Torus(double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_major_radius = 8.0,
                       double p_minor_radius = 2.0)
            : CADOperation{"Torus", {p_x, p_y, p_z, p_major_radius, p_minor_radius}, {}, {}, {}}
        {
        }
    };

    /// Fuse feature.
    struct Fuse final : CADOperation
    {
        /// @param[in] p_object_id Input feature identifier.
        /// @param[in] p_tool_id Input feature identifier.
        explicit Fuse(std::string p_object_id, std::string p_tool_id)
            : CADOperation{"Fuse", {}, {std::move(p_object_id), std::move(p_tool_id)}, {}, {}}
        {
        }
    };

    /// Cut feature.
    struct Cut final : CADOperation
    {
        /// @param[in] p_object_id Input feature identifier.
        /// @param[in] p_tool_id Input feature identifier.
        explicit Cut(std::string p_object_id, std::string p_tool_id)
            : CADOperation{"Cut", {}, {std::move(p_object_id), std::move(p_tool_id)}, {}, {}}
        {
        }
    };

    /// Intersect feature.
    struct Intersect final : CADOperation
    {
        /// @param[in] p_object_id Input feature identifier.
        /// @param[in] p_tool_id Input feature identifier.
        explicit Intersect(std::string p_object_id, std::string p_tool_id)
            : CADOperation{"Intersect", {}, {std::move(p_object_id), std::move(p_tool_id)}, {}, {}}
        {
        }
    };

    /// Fragment feature.
    struct Fragment final : CADOperation
    {
        /// @param[in] p_object_id Input feature identifier.
        /// @param[in] p_tool_id Input feature identifier.
        explicit Fragment(std::string p_object_id, std::string p_tool_id)
            : CADOperation{"Fragment", {}, {std::move(p_object_id), std::move(p_tool_id)}, {}, {}}
        {
        }
    };

    /// Translate feature.
    struct Translate final : CADOperation
    {
        /// @param[in] p_input_id Input feature identifier.
        /// @param[in] p_dx Translation component.
        /// @param[in] p_dy Translation component.
        /// @param[in] p_dz Translation component.
        explicit Translate(std::string p_input_id, double p_dx = 5.0, double p_dy = 0.0, double p_dz = 0.0)
            : CADOperation{"Translate", {p_dx, p_dy, p_dz}, {std::move(p_input_id)}, {}, {}}
        {
        }
    };

    /// Rotate feature.
    struct Rotate final : CADOperation
    {
        /// @param[in] p_input_id Input feature identifier.
        /// @param[in] p_x Origin coordinate.
        /// @param[in] p_y Origin coordinate.
        /// @param[in] p_z Origin coordinate.
        /// @param[in] p_ax Axis component.
        /// @param[in] p_ay Axis component.
        /// @param[in] p_az Axis component.
        /// @param[in] p_angle Rotation angle in radians.
        explicit Rotate(std::string p_input_id, double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_ax = 0.0,
                        double p_ay = 0.0, double p_az = 1.0, double p_angle = 1.5707963267948966)
            : CADOperation{"Rotate", {p_x, p_y, p_z, p_ax, p_ay, p_az, p_angle}, {std::move(p_input_id)}, {}, {}}
        {
        }
    };

    /// Dilate feature.
    struct Dilate final : CADOperation
    {
        /// @param[in] p_input_id Input feature identifier.
        /// @param[in] p_x Origin coordinate.
        /// @param[in] p_y Origin coordinate.
        /// @param[in] p_z Origin coordinate.
        /// @param[in] p_sx Scale factor.
        /// @param[in] p_sy Scale factor.
        /// @param[in] p_sz Scale factor.
        explicit Dilate(std::string p_input_id, double p_x = 0.0, double p_y = 0.0, double p_z = 0.0, double p_sx = 1.0,
                        double p_sy = 1.0, double p_sz = 1.0)
            : CADOperation{"Dilate", {p_x, p_y, p_z, p_sx, p_sy, p_sz}, {std::move(p_input_id)}, {}, {}}
        {
        }
    };

    /// Mirror feature.
    struct Mirror final : CADOperation
    {
        /// @param[in] p_input_id Input feature identifier.
        /// @param[in] p_a Mirror plane coefficient.
        /// @param[in] p_b Mirror plane coefficient.
        /// @param[in] p_c Mirror plane coefficient.
        /// @param[in] p_d Mirror plane coefficient.
        explicit Mirror(std::string p_input_id, double p_a = 1.0, double p_b = 0.0, double p_c = 0.0, double p_d = 0.0)
            : CADOperation{"Mirror", {p_a, p_b, p_c, p_d}, {std::move(p_input_id)}, {}, {}}
        {
        }
    };
}
