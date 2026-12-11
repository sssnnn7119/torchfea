#pragma once

#include "model/assembly.h"
#include "model/work_condition.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace torchfea
{
    class FEAController;

    /// Global residual and COO tangent of the same configuration.
    struct System
    {
        torch::Tensor m_force;    ///< Flat equilibrium residual.
        torch::Tensor m_indices;  ///< Row and column indices [2,nnz].
        torch::Tensor m_values;   ///< Tangent values [nnz].
    };

    /// Owns the resolved components, geometry and coordinate layout of one analysis.
    class Assembler final
    {
    public:
        /// Looks up the full-coordinate range of an instance or reference point.
        ///
        /// @param[in] p_name Registered instance name.
        /// @return Half-open offsets in full coordinates.
        std::pair<int64_t, int64_t> get_rgc_slice(const std::string &p_name) const;

        /// Looks up an instance in this calculation runtime.
        ///
        /// @param[in] p_name Registered instance name.
        /// @return Runtime instance.
        const Instance &get_instance(const std::string &p_name) const;

        /// Looks up a shared source part by its registered name.
        ///
        /// @param[in] p_name Registered part name.
        /// @return Referenced mesh.
        const Part &get_part(const std::string &p_name) const;

        /// Looks up a resolved reference point by its registered name.
        ///
        /// @param[in] p_name Registered reference point name.
        /// @return Resolved six-coordinate reference point.
        const ReferencePoint &get_reference_point(const std::string &p_name) const;

        /// Reports the device used by this calculation runtime.
        ///
        /// @return Runtime tensor device.
        torch::Device get_device() const
        {
            return this->m_device;
        }

        /// Reports the generation of the geometry and equation layout.
        ///
        /// @return Generation of the coordinate layout and geometry.
        uint64_t get_revision() const
        {
            return this->m_revision;
        }

        /// Creates a zero initial guess for the independent displacements.
        ///
        /// @return Zero initial reduced coordinates.
        torch::Tensor get_initial_gc() const;

        /// Rebuilds geometry, component caches and numbering from current definitions.
        void update();

        /// Applies an absolute parent-to-target load continuation fraction.
        ///
        /// @param[in] p_start Parent condition, null for the root.
        /// @param[in] p_target Target condition with a value for each load.
        /// @param[in] p_alpha Absolute continuation fraction.
        void apply(const WorkCondition *p_start, const WorkCondition &p_target, double p_alpha);

        /// Reconstructs full displacements from independent coordinates.
        ///
        /// @param[in] p_gc Reduced displacements.
        /// @return All displacements with prescribed zeros inserted.
        torch::Tensor gc_to_rgc(const torch::Tensor &p_gc) const;

        /// Assembles the full residual including prescribed-coordinate reactions.
        ///
        /// @param[in] p_gc Reduced displacements.
        /// @return Full internal minus external force, including reactions.
        torch::Tensor assemble_rgc_force(const torch::Tensor &p_gc) const;

        /// Assembles the equilibrium residual on independent coordinates.
        ///
        /// @param[in] p_gc Reduced displacements.
        /// @return Residual on independent components.
        torch::Tensor assemble_gc_force(const torch::Tensor &p_gc) const;

        /// Assembles the full residual and its COO tangent.
        ///
        /// @param[in] p_gc Reduced displacements.
        /// @return Full residual and tangent.
        System assemble_rgc_system(const torch::Tensor &p_gc) const;

        /// Assembles the reduced residual and its consistent COO tangent.
        ///
        /// @param[in] p_gc Reduced displacements.
        /// @return Reduced residual and tangent.
        System assemble_gc_system(const torch::Tensor &p_gc) const;

        /// Evaluates total internal energy minus external load potential.
        ///
        /// @param[in] p_gc Reduced displacements.
        /// @return Internal energy minus external load potential.
        torch::Tensor total_potential_energy(const torch::Tensor &p_gc) const;

    private:
        friend class FEAController;
        const Assembly &m_assembly;                            ///< Borrowed controller-owned source model.
        std::map<std::string, std::shared_ptr<Part>> m_parts;  ///< Shared source meshes.
        torch::Device m_device;                                ///< Computation device.
        /// Resolved components, cached masks and equation layout for one analysis.
        struct Runtime
        {
            std::map<std::string, std::unique_ptr<Instance>> m_instances;     ///< Owned resolved placements.
            std::map<std::string, std::unique_ptr<BaseLoad>> m_loads;         ///< Resolved loads.
            std::map<std::string, std::unique_ptr<ReferencePoint>> m_points;  ///< Owned reference points.
            std::vector<std::unique_ptr<BaseConstraint>> m_constraints;       ///< Kinematic execution order.
            std::vector<std::unique_ptr<BaseBoundary>> m_boundaries;          ///< Resolved boundary masks.
            std::map<std::string, std::pair<int64_t, int64_t>> m_slices;      ///< Full coordinate ranges.
            torch::Tensor m_fixed;    ///< Explicitly prescribed full coordinates.
            torch::Tensor m_free;     ///< Free full-coordinate indices.
            torch::Tensor m_inverse;  ///< Full-to-reduced index, -1 for fixed components.
        };
        uint64_t m_revision = 0;  ///< Incremented after a successful geometry update.
        Runtime m_runtime;        ///< Independent geometry and equation layout.
        /// Constructs an assembler borrowing the controller-owned source assembly.
        ///
        /// @param[in] p_assembly Read-only source model, valid for this assembler's entire lifetime.
        /// @param[in] p_parts Named source meshes shared with the model owner.
        /// @param[in] p_device Device for assembled geometry, coordinates and forces.
        Assembler(const Assembly &p_assembly, std::map<std::string, std::shared_ptr<Part>> p_parts,
                  torch::Device p_device);

        /// Resolves components and constructs geometry caches and equation numbering.
        void _build();

        /// Accumulates full-coordinate force entries and the optional COO tangent.
        ///
        /// @param[in] p_gc Flat independent displacement vector on the runtime device, float64.
        /// @param[in] p_tangent Whether to evaluate the consistent tangent along with the force.
        /// @return Full residual and optional tangent COO indices and values.
        System _assemble(const torch::Tensor &p_gc, bool p_tangent) const;
    };
}  // namespace torchfea
