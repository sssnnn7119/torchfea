#include "assembly/loads/spring_rp_point.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        const bool registered = LoadDefinition::register_type<SpringRpPointDefinition>();
    } // namespace

    void SpringRpPointParameters::set_rest_length(const torch::Tensor &p_rest_length)
    {
        if (!this->m_values.defined() && !p_rest_length.defined())
        {
            return;
        }
        const at::AutoGradMode guard(true);
        const auto values = this->m_values.defined() ? this->m_values : torch::zeros({4}, torch::kDouble);
        const auto k = values.slice(0, 0, 1);
        const auto point = values.slice(0, -3);
        if (p_rest_length.defined())
        {
            TORCH_CHECK(p_rest_length.is_floating_point() && p_rest_length.numel() == 1,
                        "Expected a scalar spring rest length.");
            this->m_values = torch::cat({k, p_rest_length.to(values).reshape({1}), point});
        }
        else
        {
            this->m_values = torch::cat({k, point});
        }
    }

    void SpringRpPointDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.text(this->m_rp_name);
    }

    std::shared_ptr<const LoadDefinition> SpringRpPointDefinition::read_fields(archive::Reader &p_in)
    {
        const auto rp_name = p_in.text();
        return std::make_shared<SpringRpPointDefinition>(rp_name);
    }

    std::shared_ptr<BaseLoad> SpringRpPointDefinition::_create_component() const
    {
        return std::shared_ptr<SpringRpPoint>(new SpringRpPoint(this->shared_from_this()));
    }

    void SpringRpPoint::set_required_DoFs(std::span<uint8_t> p_mask) const
    {
        const auto assembly = this->get_parent().lock();
        TORCH_CHECK(assembly, "Component has no assembly.");
        const auto &def = this->get_definition();
        const auto [start, end] = assembly->get_reference_point(def.m_rp_name).get_rgc_slice();
        std::fill(p_mask.begin() + start, p_mask.begin() + end - 3, 1);
    }

    void SpringRpPoint::prepare()
    {
        const auto assembly = this->get_parent().lock();
        const auto &point = assembly->get_reference_point(this->get_definition().m_rp_name);
        this->m_reference = point.get_node();
        this->m_force_indices = point.get_translation_indices();
        this->m_tangent_indices = ForceAndTangent::dense_coo_indices(this->m_force_indices);
    }

    std::shared_ptr<LoadParameters> SpringRpPoint::interpolate_parameters(const LoadParameters *,
                                                                          const LoadParameters &p_target,
                                                                          const double) const
    {
        const auto *target = dynamic_cast<const SpringRpPointParameters *>(&p_target);
        TORCH_CHECK(target && target->m_values.defined(), "Expected SpringRpPointParameters.");

        return std::make_shared<SpringRpPointParameters>(*target);
    }

    torch::Tensor SpringRpPoint::_rest_length(const torch::Tensor &p_values) const
    {
        if (p_values.numel() == 5)
        {
            return p_values[1];
        }
        return (p_values.slice(0, -3) - this->m_reference).norm();
    }

    torch::Tensor SpringRpPoint::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto values = this->_get_values();
        return -.5 * values[0] * (this->_separation(p_rgc).norm() - this->_rest_length(values)).square();
    }

    torch::Tensor SpringRpPoint::_separation(const torch::Tensor &p_rgc) const
    {
        const auto u = p_rgc.index_select(0, this->m_force_indices);
        return this->_get_values().slice(0, -3) - this->m_reference - u;
    }

    ForceAndTangent SpringRpPoint::_evaluate(const torch::Tensor &p_rgc, const bool p_tangent) const
    {
        const auto values = this->_get_values();
        const auto d = this->_separation(p_rgc);
        const auto length = d.norm();
        if (length.item<double>() < 1e-16)
        {
            return {{this->m_force_indices, p_rgc.new_zeros({this->m_force_indices.numel()}) + values.sum() * 0.},
                    this->m_force_indices.new_empty({2, 0}),
                    p_rgc.new_empty({0})};
        }
        const auto n = d / length;
        const auto extension = length - this->_rest_length(values);
        const auto f = values[0] * extension * n;
        const ForceContribution force{this->m_force_indices, f};
        if (!p_tangent)
        {
            return {force, {}, {}};
        }
        const auto nn = torch::outer(n, n);
        const auto k = values[0] * (nn + extension / length * (torch::eye(3, p_rgc.options()) - nn));
        return {force, this->m_tangent_indices, -k.flatten()};
    }

    std::shared_ptr<BaseLoad> SpringRpPoint::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<SpringRpPoint>(new SpringRpPoint(this->m_definition));
        copy->m_device = p_device;
        copy->m_rgc_slice = this->m_rgc_slice;

        if (this->m_force_indices.defined())
        {
            copy->m_force_indices = this->m_force_indices.to(p_device);
            copy->m_reference = this->m_reference.to(p_device);
            copy->m_tangent_indices = this->m_tangent_indices.to(p_device);
        }
        return copy;
    }
} // namespace torchfea
