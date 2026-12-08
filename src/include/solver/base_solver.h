#pragma once

#include "model/assembly.h"
#include "solver/base_result.h"

namespace torchfea
{
    /// Binds a solver to the assembly whose equations it solves.
    class BaseSolver : public Serializable
    {
      public:
        /// Stable Python-compatible name used by model archives.
        static constexpr auto m_archive_name = archive_name(Serializable::m_archive_name, "BaseSolver");

        /// Retains the assembly used by subsequent solves.
        ///
        /// @param[in] p_assembly Assembly that owns the model registries and coordinate layout.
        virtual void initialize(std::shared_ptr<Assembly> p_assembly);
        /// Advances the static load and stores the last accepted equilibrium state.
        ///
        /// @param[in] p_GC0 Initial reduced coordinates [n_free]. An undefined tensor selects the
        ///     assembly state.
        /// @param[in] p_need_jacobian Compute displacement derivatives with respect to load parameters
        ///     when true.
        /// @return Equilibrium result containing the last accepted coordinates and convergence flag.
        virtual std::shared_ptr<BaseResult> solve(const torch::Tensor &p_GC0 = {},
                                                  bool p_need_jacobian = false) = 0;
        /// Assembly that owns the model registries and coordinate layout.
        std::shared_ptr<Assembly> m_assembly;
    };
} // namespace torchfea
