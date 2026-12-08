#pragma once

#include <ATen/core/ivalue.h>

#include <memory>
#include <string>
#include <vector>

namespace torchfea::detail
{
    class TensorGraph;
}

namespace torchfea
{
    /// Common polymorphic base of the Python model's Serializable hierarchy.
    class Serializable
    {
      public:
        /// Releases a model object through its polymorphic base.
        virtual ~Serializable() = default;

        /// Returns the persistent attribute names for this concrete type.
        ///
        /// @return Selected Python attribute names, including nullable fields.
        std::vector<std::string> serialized_attributes() const;
        /// Returns the Python class identifier from the complete direct-base chain.
        ///
        /// @return Dot-separated serialization identifier.
        std::string _get_obj_name() const;
        /// Returns the embedded C++ source for this object's concrete class.
        ///
        /// @return Native class declaration and implementation.
        std::string _get_source_code() const;
        /// Collects source text for the native serialization registry.
        ///
        /// @return Dictionary of fully qualified Python class identifiers to C++ source.
        static const c10::impl::GenericDict &_subclass_source_code();
        /// Serializes persistent fields and marks excluded attributes with the Python NoneType tag.
        ///
        /// @return Attribute dictionary paired with the concrete class identifier.
        c10::IValue _serialize() const;
        /// Restores a built-in native object from a tagged Python attribute dictionary.
        ///
        /// @param[in] p_data Serialized pair of attribute dictionary and class name.
        /// @return Restored object with its concrete runtime type.
        static std::shared_ptr<Serializable> _deserialize(const c10::IValue &p_data);
        /// Encodes a scalar, tensor or container with the Python serializer's type and precision.
        ///
        /// @param[in] p_obj Untagged value to encode.
        /// @return Tagged value for a NumPy object array.
        static c10::IValue _serialize_obj(const c10::IValue &p_obj);
        /// Decodes a scalar, tensor or container and restores the default floating dtype.
        ///
        /// @param[in] p_data Tagged member of a serialized object.
        /// @return Decoded member value.
        static c10::IValue _deserialize_obj(const c10::IValue &p_data);

        /// Enumerates tensor-backed instance attributes during recursive solver cleanup.
        ///
        /// @param[in,out] p_graph Traversal retaining the set of objects already visited.
        virtual void detach_tensor_attributes(detail::TensorGraph &p_graph) {}

      private:
        /// Collects native attributes under their Python names in serialization order.
        ///
        /// @return Dictionary of attribute names to tagged values or exclusion markers.
        c10::impl::GenericDict attribute_values() const;
    };
} // namespace torchfea
