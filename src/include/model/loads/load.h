#pragma once
#include <stdexcept>
#include <string>
#include <ATen/ATen.h>
namespace torchfea
{
    enum class LoadKind
    {
        pressure,
        body_force,
        concentrated_force,
        moment,
        penalty_dof,
        spring_rp_rp,
        spring_rp_point
    };
    /// Stores the numerical fields encoded in a model archive.
    struct Load
    {
        LoadKind m_kind;
        std::string m_instance, m_set, m_name;
        at::Tensor m_parameters;
        /// Counts the parameters expected for this load's type.
        /// @return Number of scalar entries in the numerical record.
        size_t parameter_count() const
        {
            switch (m_kind)
            {
            case LoadKind::pressure:
                return 1;
            case LoadKind::body_force:
            case LoadKind::concentrated_force:
            case LoadKind::moment:
                return 3;
            case LoadKind::penalty_dof:
            case LoadKind::spring_rp_rp:
                return 2;
            case LoadKind::spring_rp_point:
                return 5;
            }
            throw std::invalid_argument("Unknown load kind");
        }
        int m_reference = -1;
        int64_t m_local_dof = -1; ///< Coordinate within the selected instance or reference point.
        int m_second_reference = -1; ///< Second reference point for a two-point load.
    };
} // namespace torchfea
