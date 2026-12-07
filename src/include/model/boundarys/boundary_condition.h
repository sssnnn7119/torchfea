#pragma once
#include "model/boundarys/base.h"

namespace torchfea
{
    class Assembly;

    /// Prescribes zero displacement components on a named instance node set.
    class Boundary_Condition final : public BaseBoundary
    {
      public:
        /// Creates a boundary on the named instance and local node set.
        /// @param[in] instance_name Instance that owns the set.
        /// @param[in] set_nodes_name Node set to constrain.
        /// @param[in] indexDoF Cartesian components fixed on each node.
        Boundary_Condition(std::string instance_name, std::string set_nodes_name,
                           std::vector<int64_t> indexDoF = {0, 1, 2});

        /// Resolves the local node rows and the target RGC block.
        /// @param[in] assembly Assembly with initialized instance coordinate indices.
        void initialize(const Assembly &assembly) override;

        /// Contributes the selected components to the placed mesh reduction.
        /// @param[in] assembly Assembly providing placed node sets.
        /// @param[in,out] p_nodes Component masks in mesh order.
        /// @param[in,out] p_reference_points Component masks in reference-point order.
        void apply(const Assembly &assembly, std::vector<int> &p_nodes,
                   std::vector<int> &p_reference_points) const override;

        /// Saves the named instance and node set together with the component selection.
        /// @return Persistent fields of the boundary.
        std::map<std::string, c10::IValue> _serialize() const override;

      private:
        std::string instance_name; ///< Instance that owns the constrained nodes.
        std::string set_nodes_name; ///< Local node set to constrain.
    };
} // namespace torchfea
