#pragma once

#include "model/assembly.h"
#include "solver/base_result.h"

#include <memory>
#include <vector>

namespace torchfea
{
    /// Owns the analysis coordinates and binds to the assembly whose equations it solves.
    class BaseSolver : public Serializable
    {
      public:
        /// Stable Python-compatible name used by model archives.
        static constexpr auto m_archive_name = archive_name(Serializable::m_archive_name, "BaseSolver");

        /// Binds an initialized assembly and creates fresh initial analysis coordinates.
        ///
        /// @param[in] p_assembly Assembly whose objects, coordinate layout and free masks are initialized.
        virtual void initialize(std::shared_ptr<Assembly> p_assembly);
        /// Advances the static load and stores the last accepted equilibrium state.
        ///
        /// @param[in] p_GC0 Initial reduced coordinates [n_free]. An undefined tensor selects the
        ///     solver's retained full coordinates, projected through the assembly's current free masks.
        /// @param[in] p_need_jacobian Compute displacement derivatives with respect to load parameters
        ///     when true.
        /// @return Equilibrium result containing the last accepted coordinates and convergence flag.
        virtual std::shared_ptr<BaseResult> solve(const torch::Tensor &p_GC0 = {},
                                                  bool p_need_jacobian = false) = 0;
        /// Visits the assembly and analysis coordinates during cleanup or device transfer.
        ///
        /// @param[in,out] p_graph Traversal retaining object identities and shared storage.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

        /// Assembly that owns the model registries and coordinate layout.
        std::shared_ptr<Assembly> m_assembly;
        /// Retained full coordinates in assembly block order; nodal blocks are [n, 3], reference blocks [6].
        std::vector<torch::Tensor> m_RGC;
        /// Reduced coordinates [n_free] at initialization or the last accepted equilibrium.
        torch::Tensor m_GC;
    };
} // namespace torchfea
