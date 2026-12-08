#pragma once

#include "interfaces.h"
#include "model/elements/dimension3/surfaces/surfaces.h"

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace torchfea
{
    class Part;

    /// Python _Surfaces, adapted because an underscore followed by a capital is reserved in C++.
    class Surfaces : public Serializable
    {
      public:
        /// Stable Python-compatible name used by model archives.
        static constexpr auto m_archive_name = archive_name(Serializable::m_archive_name, "_Surfaces");

        /// Looks up the initialized surface elements for a named set.
        ///
        /// @param[in] p_name Name of the requested registry entry.
        /// @return Initialized surface blocks for the selected key.
        std::vector<std::shared_ptr<BaseSurface>> get_elements(const std::string &p_name) const;
        /// Returns the triangulated connectivity of a named set.
        ///
        /// @param[in] p_name Name of the requested registry entry.
        /// @return Triangle connectivity for the selected surface set.
        torch::Tensor get_trimesh(const std::string &p_name) const;
        /// Returns face groups for a named set.
        ///
        /// @param[in] p_key Named surface-set key.
        /// @return Borrowed face selections belonging to the named set.
        const std::vector<std::pair<torch::Tensor, int64_t>> &operator[](const std::string &p_key) const;
        /// Assigns face groups to a named set.
        ///
        /// @param[in] p_key Named surface-set key.
        /// @param[in] p_value Element selections paired with local face numbers.
        void setitem(const std::string &p_key, std::vector<std::pair<torch::Tensor, int64_t>> p_value);
        /// Implements Python membership and keys in insertion order.
        ///
        /// @param[in] p_key Named surface-set key.
        /// @return True if the surface key is registered.
        bool contains(const std::string &p_key) const;
        /// Lists the registered surface sets.
        ///
        /// @return Registered surface keys in insertion order.
        std::vector<std::string> keys() const;
        /// Resolves and initializes all named faces against the supplied part.
        ///
        /// @param[in] p_part Part supplying the reference node coordinates.
        void initialize(const Part &p_part);

        /// Detaches this object's tensor attributes for the solver cleanup traversal.
        ///
        /// @param[in,out] p_graph Traversal retaining object identities and shared storage.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

        /// Face selections indexed by surface name.
        std::map<std::string, std::vector<std::pair<torch::Tensor, int64_t>>> m_surface_dict;
        /// Surface blocks built from each named face selection.
        std::map<std::string, std::vector<std::shared_ptr<BaseSurface>>> m_surface_elements;
        /// Whether the named surface blocks have been initialized.
        bool m_initialized = false;

      private:
        /// Face-set registration order used by keys() and initialize().
        std::vector<std::string> m_surface_order;
    };

} // namespace torchfea
