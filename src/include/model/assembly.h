#pragma once

#include "model/boundarys/base.h"
#include "model/constraints/base.h"
#include "model/instance.h"
#include "model/loads/base.h"
#include "model/reference_point.h"
#include "model/work_condition.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace torchfea
{
    /// Owns the model registries and assembles reduced static equilibrium equations.
    class Assembly : public Serializable
    {
      public:
        /// Stable Python-compatible name used by model archives.
        static constexpr auto m_archive_name = archive_name(Serializable::m_archive_name, "Assembly");

        /// Constructs the Assembly from the supplied model data.
        ///
        /// @param[in] p_device LibTorch device for assembly coordinates and assembled residuals.
        explicit Assembly(torch::Device p_device = torch::kCPU);
        Assembly(const Assembly &) = delete;
        Assembly &operator=(const Assembly &) = delete;
        /// Initializes model objects and builds the full and reduced coordinate layouts.
        void initialize();
        /// Rebuilds enabled objects, constraint order and reduced-coordinate maps.
        void define_required_DoFs();
        /// Updates the active state at the supplied full coordinates.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        void reinitialize(const std::vector<torch::Tensor> &p_RGC);
        /// Reconstructs full coordinate blocks and applies constraints then boundaries.
        ///
        /// @param[in] p_GC Reduced coordinate vector [n_free] in the order of the active masks.
        /// @return Ordered full coordinate blocks, including dependent and fixed components.
        std::vector<torch::Tensor> _GC2RGC(const torch::Tensor &p_GC) const;
        /// Packs free components from the full coordinate blocks.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @return Packed free coordinates [n_free].
        torch::Tensor _RGC2GC(const std::vector<torch::Tensor> &p_RGC) const;
        /// Applies part-level coordinate refinement in instance order.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @return Full coordinate blocks after refinement.
        std::vector<torch::Tensor> refine_RGC(const std::vector<torch::Tensor> &p_RGC) const;
        /// Assembles and reduces the static force residual.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6]. May be omitted when p_GC is supplied.
        /// @param[in] p_GC Reduced coordinate vector [n_free] in the order of the active masks. Used
        ///     when p_RGC is omitted.
        /// @return Reduced internal minus external force [n_free].
        torch::Tensor assemble_force(std::optional<std::vector<torch::Tensor>> p_RGC = {},
                                     const torch::Tensor &p_GC = {}) const;
        /// Assembles the reduced residual and sparse tangent.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6]. May be omitted when p_GC is supplied.
        /// @param[in] p_GC Reduced coordinate vector [n_free] in the order of the active masks. Used
        ///     when p_RGC is omitted.
        /// @return Reduced residual R [n_free], COO K_indices [2, nnz] and K_values [nnz].
        std::array<torch::Tensor, 3> assemble_Stiffness_Matrix(
            std::optional<std::vector<torch::Tensor>> p_RGC = {}, const torch::Tensor &p_GC = {}) const;
        /// Accumulates instance and external load contributions before reduction.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6]. May be omitted when p_GC is supplied.
        /// @param[in] p_GC Reduced coordinate vector [n_free] in the order of the active masks. Used
        ///     when p_RGC is omitted.
        /// @return Full residual R0, global COO indices K_indices, and tangent entries K_values.
        std::array<torch::Tensor, 3> _assemble_generalized_Matrix(
            std::optional<std::vector<torch::Tensor>> p_RGC = {}, const torch::Tensor &p_GC = {}) const;
        /// Sums instance energies and subtracts external load potentials.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6]. May be omitted when p_GC is supplied.
        /// @param[in] p_GC Reduced coordinate vector [n_free] in the order of the active masks. Used
        ///     when p_RGC is omitted.
        /// @return Scalar total potential energy.
        torch::Tensor _total_Potential_Energy(std::optional<std::vector<torch::Tensor>> p_RGC = {},
                                              const torch::Tensor &p_GC = {}) const;
        /// Reduces constraint terms and restricts the tangent to free coordinates.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @param[in] p_R0 Full residual before this reduction step, indexed by global coordinate
        ///     number.
        /// @param[in] p_K_indices Zero-based COO row and column indices [2, nnz] of the tangent.
        /// @param[in] p_K_values Tangent entries [nnz] in the order of the COO indices.
        /// @return Reduced residual R [n_free], COO K_indices [2, nnz] and K_values [nnz].
        std::array<torch::Tensor, 3> _assemble_reduced_Matrix(const std::vector<torch::Tensor> &p_RGC,
                                                              const torch::Tensor &p_R0,
                                                              torch::Tensor p_K_indices,
                                                              torch::Tensor p_K_values) const;
        /// Registers a named part.
        ///
        /// @param[in] p_part Shared part containing the reference mesh and element blocks.
        /// @param[in] p_name Optional registry key. Omission generates a name from the class or object
        ///     category.
        void add_part(std::shared_ptr<Part> p_part, std::optional<std::string> p_name = {});
        /// Looks up a named part.
        ///
        /// @param[in] p_name Registry key identifying the selected object.
        /// @return Shared part stored under p_name.
        std::shared_ptr<Part> get_part(const std::string &p_name) const;
        /// Removes a named part.
        ///
        /// @param[in] p_name Registry key identifying the selected object.
        void delete_part(const std::string &p_name);
        /// Registers a named instance.
        ///
        /// @param[in] p_instance Placement of a part to register.
        /// @param[in] p_name Optional registry key. Omission generates a name from the class or object
        ///     category.
        void add_instance(std::shared_ptr<Instance> p_instance, std::optional<std::string> p_name = {});
        /// Looks up a named instance.
        ///
        /// @param[in] p_name Registry key identifying the selected object.
        /// @return Shared instance stored under p_name.
        std::shared_ptr<Instance> get_instance(const std::string &p_name) const;
        /// Removes a named instance.
        ///
        /// @param[in] p_name Registry key identifying the selected object.
        void delete_instance(const std::string &p_name);
        /// Registers a named reference point.
        ///
        /// @param[in] p_rp Reference point to register.
        /// @param[in] p_name Optional registry key. Omission generates a name from the class or object
        ///     category.
        /// @return Registry key assigned to the object.
        std::string add_reference_point(std::shared_ptr<ReferencePoint> p_rp,
                                        std::optional<std::string> p_name = {});
        /// Looks up a named reference point.
        ///
        /// @param[in] p_name Registry key identifying the selected object.
        /// @return Shared reference point stored under p_name.
        std::shared_ptr<ReferencePoint> get_reference_point(const std::string &p_name) const;
        /// Removes a named reference point.
        ///
        /// @param[in] p_name Registry key identifying the selected object.
        void delete_reference_point(const std::string &p_name);
        /// Registers a named load.
        ///
        /// @param[in] p_load Load object to register.
        /// @param[in] p_name Optional registry key. Omission generates a name from the class or object
        ///     category.
        /// @return Registry key assigned to the object.
        std::string add_load(std::shared_ptr<BaseLoad> p_load, std::optional<std::string> p_name = {});
        /// Looks up a named load.
        ///
        /// @param[in] p_name Registry key identifying the selected object.
        /// @return Shared load stored under p_name.
        std::shared_ptr<BaseLoad> get_load(const std::string &p_name) const;
        /// Removes a named load.
        ///
        /// @param[in] p_name Registry key identifying the selected object.
        void delete_load(const std::string &p_name);
        /// Registers a named constraint.
        ///
        /// @param[in] p_constraint Kinematic constraint to register.
        /// @param[in] p_name Optional registry key. Omission generates a name from the class or object
        ///     category.
        /// @return Registry key assigned to the object.
        std::string add_constraint(std::shared_ptr<BaseConstraint> p_constraint,
                                   std::optional<std::string> p_name = {});
        /// Looks up a named constraint.
        ///
        /// @param[in] p_name Registry key identifying the selected object.
        /// @return Shared constraint stored under p_name.
        std::shared_ptr<BaseConstraint> get_constraint(const std::string &p_name) const;
        /// Removes a named constraint.
        ///
        /// @param[in] p_name Registry key identifying the selected object.
        void delete_constraint(const std::string &p_name);
        /// Registers a named boundary.
        ///
        /// @param[in] p_boundary Boundary condition to register.
        /// @param[in] p_name Optional registry key. Omission generates a name from the class or object
        ///     category.
        /// @return Registry key assigned to the object.
        std::string add_boundary(std::shared_ptr<BaseBoundary> p_boundary,
                                 std::optional<std::string> p_name = {});
        /// Looks up a named boundary.
        ///
        /// @param[in] p_name Registry key identifying the selected object.
        /// @return Shared boundary stored under p_name.
        std::shared_ptr<BaseBoundary> get_boundary(const std::string &p_name) const;
        /// Removes a named boundary.
        ///
        /// @param[in] p_name Registry key identifying the selected object.
        void delete_boundary(const std::string &p_name);
        /// Registers each load under its supplied name.
        ///
        /// @param[in] p_loads_dict Load objects keyed by their intended registry names.
        void add_loads(const std::map<std::string, std::shared_ptr<BaseLoad>> &p_loads_dict);
        /// Removes all named loads from the registry.
        void delete_all_loads();
        /// Resolves a name in one registry or searches for a unique object across registries.
        ///
        /// @param[in] p_name Registry key identifying the selected object.
        /// @param[in] p_obj_type Registry to search, or auto to require a unique match across
        ///     registries.
        /// @return Shared object from the selected registry.
        /// @throws std::invalid_argument If the name is missing or ambiguous, or the registry is
        ///     unknown.
        std::shared_ptr<BaseObj> get_object(const std::string &p_name,
                                            const std::string &p_obj_type = "auto") const;
        /// Captures the current load parameters and activation flags.
        ///
        /// @return Snapshot of flags and load tensor handles.
        WorkCondition get_work_conditions() const;
        /// Restores matching parameters and flags, then rebuilds the free-coordinate map.
        ///
        /// @param[in] p_workcondition Load parameters and enabled flags to restore before rebuilding the
        ///     free-coordinate map.
        void set_work_conditions(const WorkCondition &p_workcondition);
        /// Detaches this object's tensor attributes for the solver cleanup traversal.
        ///
        /// @param[in,out] p_graph Traversal retaining object identities and shared storage.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

        /// LibTorch device for assembly coordinates and assembled residuals.
        torch::Device m_device;
        /// Named parts shared by instances.
        std::map<std::string, std::shared_ptr<Part>> m_parts;
        /// Named placements of parts in the assembly.
        std::map<std::string, std::shared_ptr<Instance>> m_instances;
        /// Named reference points in the assembly.
        std::map<std::string, std::shared_ptr<ReferencePoint>> m_reference_points;
        /// Named external loads, including disabled loads.
        std::map<std::string, std::shared_ptr<BaseLoad>> m_loads;
        /// Named kinematic constraints, including disabled constraints.
        std::map<std::string, std::shared_ptr<BaseConstraint>> m_constraints;
        /// Named boundary conditions, including disabled boundary conditions.
        std::map<std::string, std::shared_ptr<BaseBoundary>> m_boundarys;
        /// Instances contributing to the active residual and tangent.
        std::vector<std::shared_ptr<Instance>> m_instances_enabled;
        /// Loads contributing to the active residual and tangent.
        std::vector<std::shared_ptr<BaseLoad>> m_loads_enabled;
        /// Enabled constraints in coordinate reconstruction order.
        std::vector<std::shared_ptr<BaseConstraint>> m_constraints_forward;
        /// Enabled constraints in reverse order for force and tangent reduction.
        std::vector<std::shared_ptr<BaseConstraint>> m_constraints_backward;
        /// Boundary conditions applied after kinematic reconstruction.
        std::vector<std::shared_ptr<BaseBoundary>> m_boundarys_enabled;
        /// Full coordinate blocks in assembly order, with nodal blocks [n, 3] and reference blocks [6].
        std::vector<torch::Tensor> m_RGC;
        /// Shape of each full coordinate block in allocation order.
        std::vector<std::vector<int64_t>> m_RGC_size;
        /// Per-block Boolean masks marking retained degrees of freedom.
        std::vector<torch::Tensor> m_RGC_remain_index;
        /// Concatenated Boolean mask selecting free coordinates from all blocks.
        torch::Tensor m_RGC_remain_index_flatten;
        /// Reduced coordinate vector [n_free] in the order of the active masks.
        torch::Tensor m_GC;
        /// Prefix sums of free coordinate counts, including the final total.
        std::vector<int64_t> m_GC_list_indexStart;
        /// Prefix sums of full coordinate counts, including the final total.
        std::vector<int64_t> m_RGC_list_indexStart;

      private:
        friend class BaseObj;
        /// Lifetime token used to invalidate object back-references when the assembly is destroyed.
        std::shared_ptr<Assembly> m_self;
        /// Python _Initializer, renamed to avoid a reserved C++ identifier.
        struct Initializer
        {
            /// Preserves the Python initialization step for registries already ordered by key.
            ///
            /// @param[in] p_assembly Assembly whose named registries determine the allocation order.
            static void _sort_objects(const Assembly &p_assembly);
            /// Links each instance to its part and records its nodal coordinate shape.
            ///
            /// @param[in,out] p_assembly Assembly that owns the model registries and coordinate layout.
            static void _initialize_instance_with_part(Assembly &p_assembly);
            /// Allocates coordinate blocks in the baseline object order.
            ///
            /// @param[in,out] p_assembly Assembly that owns the model registries and coordinate layout.
            static void _initialize_RGC(Assembly &p_assembly);
            /// Initializes parts, instances, loads, constraints and boundaries in that order.
            ///
            /// @param[in,out] p_assembly Assembly that owns the model registries and coordinate layout.
            static void _initialize_objects(Assembly &p_assembly);
            /// Collects active objects and normalizes unspecified activation flags.
            ///
            /// @param[in,out] p_assembly Assembly that owns the model registries and coordinate layout.
            static void _initialize_enabled_objects(Assembly &p_assembly);
            /// Initializes model objects and builds the full and reduced coordinate layouts.
            ///
            /// @param[in,out] p_assembly Assembly that owns the model registries and coordinate layout.
            static void initialize(Assembly &p_assembly);
        };
        /// Orders constraints by coordinate dependencies and rejects competing writers or cycles.
        void _build_constraint_execution_plan();
        /// Appends a new full coordinate block and records its global offset.
        ///
        /// @param[in] p_size Dimensions of the new coordinate block.
        /// @return Zero-based block index in the full coordinate list.
        int64_t _allocate_RGC(const std::vector<int64_t> &p_size);
    };
} // namespace torchfea
