#pragma once

#include "interfaces.h"
#include "model/elements/dimension3/surfaces/surfaces.h"

#include <torch/ordered_dict.h>

namespace torchfea
{
    class Part;
    using SurfaceSet = std::vector<std::pair<torch::Tensor, int64_t>>;

    /// Python _Surfaces, adapted because an underscore followed by a capital is reserved in C++.
    class Surfaces : public Serializable
    {
      public:
        /// Looks up the initialized surface elements for a named set.
        SurfaceList get_elements(const std::string &p_name) const;
        /// Returns the triangulated connectivity of a named set.
        torch::Tensor get_trimesh(const std::string &p_name) const;
        /// Returns face groups for a named set.
        const SurfaceSet &operator[](const std::string &p_key) const;
        /// Assigns face groups to a named set.
        void setitem(const std::string &p_key, SurfaceSet p_value);
        /// Implements Python membership and keys in insertion order.
        bool contains(const std::string &p_key) const;
        std::vector<std::string> keys() const;
        /// Resolves and initializes all named faces against the supplied part.
        void initialize(const Part &p_part);

        torch::OrderedDict<std::string, SurfaceSet> m_surface_dict;
        torch::OrderedDict<std::string, SurfaceList> m_surface_elements;
        bool m_initialized = false;
    };

} // namespace torchfea
