#include "assembly/loads/base.h"

#include "serialization/archive.h"

#include <algorithm>
#include <vector>

namespace torchfea
{
    std::map<std::string, LoadDefinition::Registration> &LoadDefinition::_registry()
    {
        static std::map<std::string, Registration> registry;
        return registry;
    }

    std::shared_ptr<const LoadDefinition> LoadDefinition::deserialize(archive::Reader &p_in)
    {
        const auto record = p_in.begin_record();
        const auto &registry = LoadDefinition::_registry();
        const auto entry = registry.find(p_in.text());
        if (entry == registry.end())
        {
            return {};
        }
        return entry->second.m_read_fields(p_in);
    }

    void LoadParameters::serialize(archive::Writer &p_out) const
    {
        this->check_values();
        const auto record = p_out.begin_record(this->get_type());
        p_out.tensor(this->m_values);
    }

    std::shared_ptr<const LoadParameters> LoadParameters::deserialize(archive::Reader &p_in)
    {
        const auto record = p_in.begin_record();
        const auto &registry = LoadDefinition::_registry();
        const auto entry = registry.find(p_in.text());
        if (entry == registry.end())
        {
            return {};
        }
        auto parameters = entry->second.m_create_parameters();
        parameters->m_values = p_in.tensor();
        parameters->check_values();
        return parameters;
    }

    void LoadParameters::_check_values(const int64_t p_count, const bool p_optional_length) const
    {
        TORCH_CHECK(
            this->m_values.defined() && this->m_values.scalar_type() == torch::kDouble && this->m_values.dim() == 1 &&
                (this->m_values.numel() == p_count || (p_optional_length && this->m_values.numel() == p_count + 1)),
            "Invalid flat load parameter vector.");
    }

    void LoadParameters::_pack(std::initializer_list<std::pair<torch::Tensor, int64_t>> p_fields,
                               const bool p_optional_last)
    {
        if (std::none_of(p_fields.begin(), p_fields.end(), [](const auto &field) { return field.first.defined(); }))
        {
            return;
        }
        const at::AutoGradMode guard(true);
        std::vector<torch::Tensor> fields;
        fields.reserve(p_fields.size());
        for (const auto &[value, width] : p_fields)
        {
            if (!value.defined() && p_optional_last && fields.size() + 1 == p_fields.size())
            {
                break;
            }
            TORCH_CHECK(value.defined() && value.is_floating_point() && value.numel() == width,
                        "Expected a floating load field with ", width, " entries.");
            fields.push_back(value.to(torch::kCPU, torch::kDouble).reshape({width}));
        }
        this->m_values = torch::cat(fields);
    }

    torch::Tensor LoadParameters::_get_field(const int64_t p_start, const int64_t p_count) const
    {
        if (!this->m_values.defined() || p_start >= this->m_values.numel())
        {
            return {};
        }
        const at::AutoGradMode guard(true);
        const auto field = this->m_values.narrow(0, p_start, p_count);
        return p_count == 1 ? field.squeeze(0).clone() : field.clone();
    }

    void LoadParameters::_set_field(const int64_t p_start, const int64_t p_count, const torch::Tensor &p_value,
                                    const int64_t p_required)
    {
        const at::AutoGradMode guard(true);
        if (!p_value.defined() && p_start == p_required)
        {
            if (this->m_values.defined())
            {
                this->m_values = this->m_values.slice(0, 0, p_required).clone();
            }
            return;
        }
        TORCH_CHECK(p_value.defined() && p_value.is_floating_point() && p_value.numel() == p_count,
                    "Expected a floating load field with ", p_count, " entries.");
        // A complete replacement must release the previous field's autograd graph.
        if (p_start == 0 && p_count == p_required && (!this->m_values.defined() || this->m_values.numel() == p_count))
        {
            this->m_values = p_value.to(torch::kCPU, torch::kDouble).reshape({p_count}).clone();
            return;
        }
        const auto values = this->m_values.defined() ? this->m_values : torch::zeros({p_required}, torch::kDouble);
        this->m_values = torch::cat(
            {values.slice(0, 0, p_start), p_value.to(values).reshape({p_count}), values.slice(0, p_start + p_count)});
    }
} // namespace torchfea
