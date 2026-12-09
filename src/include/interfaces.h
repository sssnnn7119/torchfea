#pragma once

#include <ATen/core/ivalue.h>

#include <algorithm>
#include <array>
#include <concepts>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <typeindex>
#include <utility>
#include <vector>

namespace torchfea::detail
{
    class TensorGraph;
}

namespace torchfea
{
    /// Exposes retained tensors and child objects to a shared cleanup or device-transfer traversal.
    class TensorTraversable
    {
      public:
        /// Releases an object through its tensor-traversal interface.
        virtual ~TensorTraversable() = default;
        /// Enumerates this object's tensor attributes and traversable children.
        ///
        /// @param[in,out] p_graph Shared traversal selecting cleanup or device transfer and tracking
        ///     visited objects.
        virtual void detach_tensor_attributes(detail::TensorGraph &p_graph) = 0;
    };

    /// Common polymorphic base of the Python model's Serializable hierarchy.
    class Serializable : public TensorTraversable
    {
      public:
        /// Stable Python-compatible name used by model archives.
        static constexpr auto m_archive_name = std::to_array("Serializable");

        /// Releases a model object through its polymorphic base.
        ~Serializable() override = default;

        /// Registers a compiled subclass before models using it are saved or loaded.
        ///
        /// @tparam T Concrete class returned by the factory.
        /// @tparam Base Registered direct parent in the archive's inheritance chain.
        /// @param[in] p_name Stable class name without the parent prefix.
        /// @param[in] p_factory Constructs T from decoded fields, including inherited attributes.
        ///     Nested Serializable values retain their tags for _deserialize().
        /// @return Fully qualified archive name. Duplicate types or names raise an exception.
        template <class T, class Base>
            requires std::derived_from<T, Base> && std::derived_from<Base, Serializable> && (!std::same_as<T, Base>)
        static std::string register_subclass(
            const std::string &p_name,
            std::function<std::shared_ptr<T>(const std::map<std::string, c10::IValue> &)> p_factory)
        {
            return register_subclass(typeid(T), typeid(Base), p_name, std::move(p_factory));
        }

        /// Returns the persistent attribute names for this concrete type.
        ///
        /// @return Selected Python attribute names, including nullable fields.
        std::vector<std::string> serialized_attributes() const;
        /// Returns the short name used for default assembly keys and diagnostics.
        /// Unregistered subclasses inherit the name of their closest built-in base.
        ///
        /// @return Borrowed name backed by static storage or a permanent registry entry.
        virtual std::string_view class_name() const noexcept;
        /// Extracts the final component of an archive name.
        ///
        /// @param[in] p_archive_name Dot-separated name whose storage must outlive the returned view.
        /// @return View of the local class name in the same storage.
        static constexpr std::string_view short_archive_name(const std::string_view p_archive_name) noexcept
        {
            const auto separator = p_archive_name.rfind('.');
            return separator == std::string_view::npos ? p_archive_name : p_archive_name.substr(separator + 1);
        }

        /// Returns the Python class identifier from the complete direct-base chain.
        ///
        /// @return Dot-separated serialization identifier.
        std::string _get_obj_name() const;
        /// Serializes persistent fields and marks excluded attributes with the Python NoneType tag.
        ///
        /// @return Attribute dictionary paired with the concrete class identifier.
        c10::IValue _serialize() const;
        /// Restores a registered native object from a tagged Python attribute dictionary.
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

        /// Provides an empty traversal for serializable objects with no retained tensors or children.
        ///
        /// @param[in,out] p_graph Shared cleanup or device-transfer traversal.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override {}

      protected:
        /// Builds the terminated archive identifier of a derived class at compile time.
        ///
        /// @param[in] p_parent Parent archive identifier, including its terminator.
        /// @param[in] p_name Stable local class name, including its terminator.
        /// @return Parent and local name separated by a dot, with a final null terminator.
        template <std::size_t P, std::size_t N>
        static consteval std::array<char, P + N> archive_name(const std::array<char, P> &p_parent,
                                                             const char (&p_name)[N])
        {
            std::array<char, P + N> name{};
            std::copy_n(p_parent.begin(), P - 1, name.begin());
            name[P - 1] = '.';
            std::copy_n(p_name, N, name.begin() + P);
            return name;
        }

        /// Collects native attributes under their Python names in serialization order.
        /// Overrides extend the parent's dictionary with _serialize_obj(value) or child->_serialize().
        ///
        /// @return Dictionary of attribute names to tagged values or exclusion markers.
        virtual c10::impl::GenericDict attribute_values() const;

      private:
        /// Installs a type-erased factory in the process registry.
        ///
        /// @param[in] p_type Concrete C++ type.
        /// @param[in] p_base Registered parent C++ type.
        /// @param[in] p_name Unqualified archive class name.
        /// @param[in] p_factory Factory receiving decoded attributes.
        /// @return Fully qualified archive name.
        static std::string register_subclass(
            std::type_index p_type, std::type_index p_base, const std::string &p_name,
            std::function<std::shared_ptr<Serializable>(const std::map<std::string, c10::IValue> &)> p_factory);
    };
} // namespace torchfea
