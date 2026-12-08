#pragma once

#include <torch/types.h>

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <variant>
#include <vector>

namespace torchfea::detail
{
    /// Traverses native object attributes for the solver's Python-style recursive graph cleanup and device
    /// transfer.
    class TensorGraph
    {
      public:
        /// Constructs a traversal for solver graph cleanup.
        TensorGraph() = default;
        /// Constructs a traversal for the controller's recursive device transfer.
        ///
        /// @param[in] p_device Destination for Python tensor attributes.
        explicit TensorGraph(torch::Device p_device) : m_device(p_device) {}

        /// Traverses an attribute represented by a NumPy array in the Python model.
        ///
        /// @tparam T Native tensor container representing a CPU NumPy attribute.
        /// @param[in,out] p_value Attribute visited during graph cleanup.
        template <class T> void detach_numpy(T &p_value)
        {
            if (!this->m_device)
            {
                this->detach(p_value);
            }
        }

        /// Replaces a tensor attribute with a detached handle sharing its storage.
        ///
        /// @param[in,out] p_value Attribute to detach; an undefined tensor is left undefined.
        void detach(torch::Tensor &p_value)
        {
            if (p_value.defined())
            {
                p_value = this->m_device ? p_value.to(*this->m_device) : p_value.detach();
            }
        }

        /// Detaches each tensor-bearing object once, including shared instances and parts.
        ///
        /// @tparam T Model or result type exposing detach_tensor_attributes.
        /// @param[in,out] p_obj Object whose tensor attributes are traversed.
        template <class T>
        void detach(T &p_obj)
            requires requires(TensorGraph &p_graph) { p_obj.detach_tensor_attributes(p_graph); }
        {
            if (this->m_visited.insert(std::addressof(p_obj)).second)
            {
                p_obj.detach_tensor_attributes(*this);
            }
        }

        /// Visits the object retained by a shared model attribute.
        ///
        /// @tparam T Pointee type.
        /// @param[in,out] p_obj Shared object; empty pointers are skipped.
        template <class T> void detach(std::shared_ptr<T> &p_obj)
        {
            if (p_obj)
            {
                this->detach(*p_obj);
            }
        }

        /// Visits each value in a tensor-bearing list.
        ///
        /// @tparam T List element type.
        /// @param[in,out] p_values Ordered list of model attributes.
        template <class T> void detach(std::vector<T> &p_values)
        {
            for (auto &value : p_values)
            {
                this->detach(value);
            }
        }

        /// Visits each value in a named registry.
        ///
        /// @tparam T Dictionary value type.
        /// @param[in,out] p_items Registry of model objects or tensor fields.
        template <class T> void detach(std::map<std::string, T> &p_items)
        {
            for (auto &item : p_items)
            {
                this->detach(item.second);
            }
        }

        /// Detaches a tensor-valued continuation factor.
        ///
        /// @param[in,out] p_value Scalar or tensor load factor.
        void detach(std::variant<double, torch::Tensor> &p_value)
        {
            if (auto *value = std::get_if<torch::Tensor>(&p_value))
            {
                this->detach(*value);
            }
        }

      private:
        /// Target of a device transfer, empty during solver graph cleanup.
        std::optional<torch::Device> m_device;
        /// Object addresses already visited in this traversal.
        std::unordered_set<const void *> m_visited;
    };
} // namespace torchfea::detail
