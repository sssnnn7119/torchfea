#include "torchfea/assembly.h"

#include "torchfea/part.h"
#include "torchfea/static_implicit_solver.h"
#include "torchfea/static_result.h"

namespace
{
    /// Owns a variable number of C Tensor output slots through all exceptional exits.
    class TensorOutputs
    {
    public:
        /// Allocates empty output slots in caller order.
        ///
        /// @param[in] p_count Number of outputs expected from the C API.
        explicit TensorOutputs(const size_t p_count) : m_handles(p_count, nullptr)
        {
        }
        /// Releases every output handle produced by the C API.
        ~TensorOutputs()
        {
            for (auto *handle : this->m_handles)
            {
                torchfea_destroy_tensor(handle);
            }
        }
        TensorOutputs(const TensorOutputs &) = delete;
        TensorOutputs &operator=(const TensorOutputs &) = delete;
        /// Returns writable slots for a synchronous C call.
        ///
        /// @return Output array owned by this object.
        torchfea_handle_tensor **data()
        {
            return this->m_handles.data();
        }
        /// Retains all outputs in the shared LibTorch runtime.
        ///
        /// @return Live Tensors retaining their native storage and graph.
        std::vector<torch::Tensor> values() const
        {
            std::vector<torch::Tensor> result;
            result.reserve(this->m_handles.size());
            for (const auto *handle : this->m_handles)
            {
                result.push_back(torchfea::cpp::detail::tensor(handle));
            }
            return result;
        }

    private:
        /// Owned output handles in the order returned by the C API.
        std::vector<torchfea_handle_tensor *> m_handles;
    };
}  // namespace

namespace torchfea::cpp
{
    void Part::add_surface_set(const std::string &p_name,
                               const std::vector<std::pair<torch::Tensor, int64_t>> &p_faces) const
    {
        std::vector<torch::Tensor> labels;
        std::vector<int64_t> indices;
        labels.reserve(p_faces.size());
        indices.reserve(p_faces.size());
        for (const auto &[element_labels, face_index] : p_faces)
        {
            labels.push_back(element_labels);
            indices.push_back(face_index);
        }
        const detail::TensorArguments arguments(labels);
        detail::check(torchfea_function_Part_add_surface_set(
            this->native_handle(), p_name.c_str(), arguments.data(), indices.data(), p_faces.size()));
    }

    void Part::convert_linear_to_quadratic_elements(const std::vector<std::string> &p_names,
                                                    const std::vector<std::string> &p_new_names,
                                                    const bool p_update_node_sets) const
    {
        if (!p_new_names.empty() && p_new_names.size() != p_names.size())
        {
            throw Error(TORCHFEA_INVALID_ARGUMENT,
                        "Replacement names must be empty or match the block count.");
        }
        const auto names = detail::strings(p_names);
        const auto new_names = detail::strings(p_new_names);
        detail::check(torchfea_function_Part_convert_linear_to_quadratic_elements(
            this->native_handle(),
            names.data(),
            new_names.empty() ? nullptr : new_names.data(),
            names.size(),
            p_update_node_sets));
    }

    std::vector<torch::Tensor> Assembly::gc_to_rgc(const torch::Tensor &p_gc) const
    {
        const auto count = this->get_rgc_count();
        const detail::TensorArgument coordinates(p_gc);
        TensorOutputs outputs(count);
        detail::check(torchfea_function_Assembly_gc_to_rgc(
            this->native_handle(), coordinates.get(), count, outputs.data()));
        return outputs.values();
    }

    std::vector<torch::Tensor> StaticImplicitSolver::get_vjp(const StaticResult &p_result,
                                                             const torch::Tensor &p_objective,
                                                             const std::vector<torch::Tensor> &p_inputs,
                                                             const bool p_retain_graph,
                                                             const unsigned int p_derivative_order) const
    {
        const detail::TensorArgument objective(p_objective);
        const detail::TensorArguments inputs(p_inputs);
        TensorOutputs outputs(p_inputs.size());
        detail::check(torchfea_function_StaticImplicitSolver_get_vjp(this->native_handle(),
                                                                     p_result.native_handle(),
                                                                     objective.get(),
                                                                     inputs.data(),
                                                                     p_inputs.size(),
                                                                     p_retain_graph,
                                                                     p_derivative_order,
                                                                     outputs.data()));
        return outputs.values();
    }
}  // namespace torchfea::cpp
