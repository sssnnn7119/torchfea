#pragma once
#include "bindings/definition_member.h"
#include "interfaces.h"
#include <functional>
#include <vector>

namespace torchfea
{
    class Assembly;
    struct ObjectMembers;

    /// Owns the activation and redundant coordinates of a registered model object.
    class BaseObj : public Serializable
    {
        friend struct ObjectMembers;

      public:
        /// Creates an enabled model object with an empty redundant coordinate field.
        BaseObj();
        /// Copies the model object's coordinate and activation state.
        BaseObj(const BaseObj &) = default;
        /// Moves the model object's coordinate and activation state.
        BaseObj(BaseObj &&) noexcept = default;
        /// Copies the assigned model-object state.
        BaseObj &operator=(const BaseObj &) = default;
        /// Moves the assigned model-object state.
        BaseObj &operator=(BaseObj &&) noexcept = default;
        /// Stores the object's index in the assembly's redundant coordinate list.
        /// @param[in] index Index of the object's coordinate block.
        void set_RGC_index(int64_t index);
        /// Binds the object and resolves the first flattened redundant coordinate.
        /// @param[in] assembly Assembly owning this object and its allocated coordinate layout.
        virtual void initialize(const Assembly &assembly);
        /// Returns the retained-coordinate masks of objects with no additional requirements.
        /// @param[in] RGC_remain_index Masks in assembly order.
        /// @return The same retained-coordinate masks.
        virtual std::vector<at::Tensor> set_required_DoFs(std::vector<at::Tensor> RGC_remain_index) const;
        /// Returns the redundant coordinates for objects imposing no kinematic relation.
        /// @param[in] RGC Current coordinate fields in assembly order.
        /// @return The same redundant coordinate fields.
        virtual std::vector<at::Tensor> modify_RGC(std::vector<at::Tensor> RGC) const;
        /// Prepares state used by dynamic analysis.
        virtual void initialize_dynamic() {}
        /// Refreshes transient state at a new redundant configuration.
        /// @param[in] RGC Current coordinate fields in assembly order.
        virtual void reinitialize(const std::vector<at::Tensor> &RGC) {}
        /// Collects the activation and coordinate shape used to recreate the object.
        /// @return Persistent BaseObj attributes.
        std::map<std::string, c10::IValue> _serialize() const override;
        /// Releases an owned model object.
        virtual ~BaseObj() = default;

        DefinitionMember<bool> enabled; ///< Whether the object participates in analysis.

      protected:
        DefinitionMember<c10::IValue> _RGC_requirements; ///< Shape of the object's RGC field.
        DefinitionMember<int64_t> _RGC_index; ///< Position of the field in the assembly's RGC list.
        DefinitionMember<int64_t> _index_start; ///< First flattened coordinate of the field.
        std::optional<std::reference_wrapper<const Assembly>> _assembly; ///< Owning editable assembly during initialization.
    };
} // namespace torchfea
