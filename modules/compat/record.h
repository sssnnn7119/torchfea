#pragma once

#include "assembly/assembly.h"

namespace torchfea::compat
{
    /// One (payload, type) pair from Serializable._serialize_obj.
    struct Record
    {
        c10::IValue m_value; ///< Tensor, scalar, container or dictionary of tagged attributes.
        std::string m_type;  ///< Final class name in the serialized inheritance path.

        /// Creates a missing optional attribute.
        Record() = default;

        /// @param[in] p_pair Tagged tuple from the model archive.
        explicit Record(const c10::IValue &p_pair)
        {
            TORCH_CHECK(p_pair.isTuple() && p_pair.toTupleRef().elements().size() == 2,
                        "Expected a tagged legacy attribute.");
            const auto &pair = p_pair.toTupleRef().elements();
            this->m_value = pair[0];
            const auto &tag = pair[1].toStringRef();
            this->m_type = tag.substr(tag.rfind('.') + 1);
        }

        /// @param[in] p_key Serialized attribute or dictionary key.
        /// @return Tagged value, empty for an absent optional field.
        Record get(const std::string &p_key) const
        {
            const auto fields = this->m_value.toGenericDict();
            const auto item = fields.find(p_key);
            return item == fields.end() ? Record{} : Record(item->value());
        }

        /// @param[in] p_key Required string attribute.
        /// @return Saved name or target.
        std::string text(const std::string &p_key) const
        {
            const auto field = this->get(p_key);
            TORCH_CHECK(field.m_value.isString(), "Missing legacy ", this->m_type, " field: ", p_key);
            return field.m_value.toStringRef();
        }

        /// @param[in] p_key Numeric attribute.
        /// @param[in] p_default Value for older archives omitting this attribute.
        /// @return Saved scalar or the supplied default.
        double number(const std::string &p_key, const double p_default) const
        {
            const auto field = this->get(p_key);
            return field.m_value.isNone() ? p_default : field.m_value.toScalar().toDouble();
        }

        /// @param[in] p_key Continuous model input, occasionally saved with an integer dtype.
        /// @param[in] p_optional Whether the attribute may be absent.
        /// @return Floating tensor or an undefined optional input.
        torch::Tensor tensor(const std::string &p_key, const bool p_optional = false) const
        {
            const auto field = this->get(p_key);
            if (p_optional && field.m_value.isNone())
            {
                return {};
            }
            TORCH_CHECK(field.m_value.isTensor(), "Missing legacy ", this->m_type, " tensor: ", p_key);
            const auto &value = field.m_value.toTensor();
            TORCH_CHECK(value.is_floating_point() || c10::isIntegralType(value.scalar_type(), false),
                        "Expected a real numeric tensor for ", p_key);
            return value.is_floating_point() ? value : value.to(torch::kDouble);
        }

        /// @param[in] p_key Dictionary attribute.
        /// @return Named records in their original registration order.
        std::vector<std::pair<std::string, Record>> items(const std::string &p_key) const
        {
            const auto field = this->get(p_key);
            std::vector<std::pair<std::string, Record>> result;
            if (!field.m_value.isNone())
            {
                for (const auto &item : field.m_value.toGenericDict())
                {
                    const auto &name = item.key().toStringRef();
                    TORCH_CHECK(!name.empty(), "Empty legacy name in ", p_key);
                    result.emplace_back(name, Record(item.value()));
                }
            }
            return result;
        }

        /// @return Local indices from a tensor, a scalar or a tagged integer list.
        std::vector<int64_t> indices() const;

        /// @return Whether the object participates in the saved configuration.
        bool enabled() const
        {
            const auto flag = this->get("enabled");
            return flag.m_value.isNone() || flag.m_value.toBool();
        }
    };

    /// @param[in] p_part Legacy mesh with label-based surfaces.
    /// @return Current part with block-local surface rows.
    PartDefinition convert_part(const Record &p_part);

    /// Separates saved load targets from their numeric work-condition inputs.
    /// @param[in] p_assembly Legacy assembly attributes.
    /// @param[in,out] p_definition Destination model.
    /// @return Root step with the saved load values.
    WorkCondition convert_loads(const Record &p_assembly, AssemblyDefinition &p_definition);
}  // namespace torchfea::compat
