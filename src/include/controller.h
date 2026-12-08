#pragma once

#include "inp.h"
#include "model/assembly.h"
#include "solver/base_solver.h"

namespace torchfea
{
    /// Owns the model assembly and the solver that operates on it.
    class FEAController : public Serializable
    {
      public:
        /// Constructs an empty controller.
        ///
        /// @param[in] p_maximum_iteration Iteration argument retained from the Python constructor.
        explicit FEAController(int64_t p_maximum_iteration = 10000);
        /// Computes a fresh identity from the persistent model definition.
        ///
        /// @return Eight-digit hexadecimal checksum of the current model.
        std::string get_model_hash() const;
        /// Computes the result-view identity that permits changes to load parameters.
        ///
        /// @return Eight-digit compatibility checksum.
        std::string get_result_compatibility_hash() const;
        /// Returns the model identity after recomputing it from current attributes.
        ///
        /// @return Current strict model checksum.
        std::string model_hash() const;

        /// Initializes the assembly, then binds the same assembly to the solver.
        void initialize();
        /// Solves the model and pairs the returned equilibrium with its pre-initialization identities.
        ///
        /// @param[in] p_GC0 Optional starting reduced coordinates.
        /// @param[in] p_if_initialize Initialize the model before solving, or reuse the existing layout.
        /// @param[in] p_need_jacobian Compute displacement derivatives with respect to load parameters.
        /// @return Result from the configured solver.
        std::shared_ptr<BaseResult> solve(const torch::Tensor &p_GC0 = {}, bool p_if_initialize = true,
                                          bool p_need_jacobian = false);
        /// Recursively moves model tensors to a device, preserving their autograd history.
        ///
        /// @param[in] p_device Destination LibTorch device.
        void change_device(const torch::Device &p_device);
        /// Saves the model definition and its identity to a NumPy archive.
        ///
        /// @param[in] p_path Destination NPZ path.
        /// @param[in] p_if_save_source_code Include the registered class sources.
        void save_model(const std::filesystem::path &p_path, bool p_if_save_source_code = true) const;
        /// Creates an editable Abaqus static job from the undeformed assembly.
        ///
        /// @param[in] p_nlgeom Enable geometric nonlinearity in the Abaqus step.
        /// @param[in] p_initial_increment Initial load increment.
        /// @param[in] p_minimum_increment Smallest permitted load increment.
        /// @param[in] p_maximum_increment Largest permitted load increment.
        /// @param[in] p_maximum_increments Maximum increments in the static step.
        /// @param[in] p_native_interactions Allow ideal connector representations for penalty joints.
        /// @return Abaqus deck with shared, editable keyword views.
        inp::FEA_INP to_inp(bool p_nlgeom = true, double p_initial_increment = .1,
                            double p_minimum_increment = 1e-6, double p_maximum_increment = .1,
                            int64_t p_maximum_increments = 1000, bool p_native_interactions = false) const;
        /// Writes the complete undeformed static job after validating all model objects.
        ///
        /// @param[in] p_path Destination for the complete static job.
        /// @param[in] p_nlgeom Enable geometric nonlinearity in the Abaqus step.
        /// @param[in] p_initial_increment Initial load increment.
        /// @param[in] p_minimum_increment Smallest permitted load increment.
        /// @param[in] p_maximum_increment Largest permitted load increment.
        /// @param[in] p_maximum_increments Maximum increments in the static step.
        /// @param[in] p_native_interactions Allow ideal connector representations for penalty joints.
        void export_inp(const std::filesystem::path &p_path, bool p_nlgeom = true,
                        double p_initial_increment = .1, double p_minimum_increment = 1e-6,
                        double p_maximum_increment = .1, int64_t p_maximum_increments = 1000,
                        bool p_native_interactions = false) const;
        /// Reconstructs the redundant coordinate blocks from the current reduced layout.
        ///
        /// @param[in] p_GC Reduced coordinates.
        /// @return Per-object redundant coordinates.
        std::vector<torch::Tensor> GC2RGC(const torch::Tensor &p_GC) const;
        /// Collects reduced coordinates from the redundant blocks.
        ///
        /// @param[in] p_RGC Per-object redundant coordinates.
        /// @return Reduced coordinates in the active degree-of-freedom order.
        torch::Tensor RGC2GC(const std::vector<torch::Tensor> &p_RGC) const;
        /// Restores load parameters and enabled flags in the assembly.
        ///
        /// @param[in] p_work_conditions Work condition to apply.
        void set_work_conditions(const WorkCondition &p_work_conditions);

        /// Assembly holding the parts, instances and analysis definitions.
        std::shared_ptr<Assembly> m_assembly;
        /// Solver selected by the caller.
        std::shared_ptr<BaseSolver> m_solver;

      private:
        friend class Serializable;
        /// Persistent CAD attributes retained verbatim when reading a Python model.
        c10::IValue m_cad;
        /// Identity captured at the last explicit model hash check.
        mutable std::string m_model_hash;

        /// Visits the shared assembly and solver object graphs for a device transfer.
        ///
        /// @param[in] p_device Destination LibTorch device.
        void _change_device_recursive(const torch::Device &p_device);
    };

    /// Loads a model, restores object links and rebuilds its coordinate layout.
    ///
    /// @param[in] p_path Input NPZ path.
    /// @return Initialized native controller.
    std::shared_ptr<FEAController> load_model(const std::filesystem::path &p_path);
    /// Extracts the source text stored in a model archive.
    ///
    /// @param[in] p_path Source NPZ path.
    /// @param[in] p_path_out Output text file.
    void retrieve_source_code(const std::filesystem::path &p_path, const std::filesystem::path &p_path_out);
} // namespace torchfea
