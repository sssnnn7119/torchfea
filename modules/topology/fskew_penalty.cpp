#include "fskew_penalty.h"

#include "part/elements/dimension3/element_3d.h"
#include "serialization/definition.h"

namespace torchfea::topology
{
    namespace
    {
        const bool registered = archive::registry().m_energies.add<FSkewPenaltyDefinition>("FSkewPenalty");
    }  // namespace

    void FSkewPenaltyDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_parameters.m_penalty_factor);
    }

    std::shared_ptr<const ElementEnergyDefinition> FSkewPenaltyDefinition::deserialize(archive::Reader &p_in)
    {
        return std::make_shared<FSkewPenaltyDefinition>(FSkewPenaltyParameters(p_in.tensor()));
    }

    std::shared_ptr<ElementEnergy> FSkewPenaltyDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<FSkewPenaltyDefinition>(*this);
        }
        return std::shared_ptr<FSkewPenalty>(new FSkewPenalty(std::move(definition)));
    }

    torch::Tensor FSkewPenaltyRuntime::get_potential_energy(const torch::Tensor &p_u) const
    {
        const auto skew = this->_skew(p_u);
        return (skew.square().sum({2, 3, 4}) * this->m_weighted_factor).sum();
    }

    std::pair<torch::Tensor, torch::Tensor> FSkewPenaltyRuntime::get_force_and_tangent(const torch::Tensor &p_u,
                                                                                       const bool p_tangent) const
    {
        const auto skew = this->_skew(p_u);
        const auto weighted = (4. * this->m_weighted_factor).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1);
        const auto force = torch::einsum("eqkij,eqaij->eak", {skew * weighted, this->m_hessians});
        if (!p_tangent)
        {
            return {force, {}};
        }
        // Each 3x3 block is tr(M) I - M, with M_IJ = sum(q,j) 4 w gamma H_a,Jj H_b,Ij.
        const auto product = torch::einsum("eqakj,eqbij->eabik", {this->m_hessians * weighted, this->m_hessians});
        const auto trace = product.diagonal(0, -2, -1).sum(-1);
        return {force, trace.unsqueeze(-1).unsqueeze(-1) * torch::eye(3, product.options()) - product};
    }

    void FSkewPenaltyRuntime::initialize()
    {
        const auto solid = this->get_parent().lock();
        TORCH_CHECK(solid, "Missing solid runtime.");
        const auto &weights = solid->m_weights;
        const auto &input = this->m_penalty_factor;
        TORCH_CHECK(input.defined() && input.is_floating_point() &&
                        (input.dim() == 0 || input.sizes() == weights.sizes() ||
                         input.sizes() == c10::IntArrayRef({weights.size(0), 1})),
                    "FSkew penalty must be a floating scalar, [E,1] or [E,Q] for block shape ", weights.sizes(), ".");
        const auto factor = input.to(weights);
        TORCH_CHECK((torch::isfinite(factor) & (factor >= 0.)).all().item<bool>(),
                    "FSkew penalty must be finite and nonnegative.");
        this->m_weighted_factor = factor * weights;
        this->m_penalty_factor = factor.expand_as(weights);
        this->m_hessians = solid->get_shape_hessians();
    }

    torch::Tensor FSkewPenaltyRuntime::_skew(const torch::Tensor &p_u) const
    {
        const auto gradient = torch::einsum("eak,eqaij->eqkij", {p_u, this->m_hessians});
        // Exchange the displacement component with the first derivative axis.
        return gradient - gradient.transpose(2, 3);
    }

    void FSkewPenalty::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected FSkewPenaltyParameters.");
        this->m_parameters = parameters->clone();
    }

    FSkewPenaltyRuntime &FSkewPenalty::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const FSkewPenaltyRuntime &FSkewPenalty::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const FSkewPenaltyRuntime> FSkewPenalty::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

    void FSkewPenalty::clear_runtimes()
    {
        this->m_runtimes.clear();
    }

    FSkewPenalty::FSkewPenalty(std::shared_ptr<const Definition> p_definition)
        : m_definiition(std::move(p_definition)), m_parameters(this->m_definiition->m_parameters.detached())
    {
    }

    std::shared_ptr<ElementEnergyRuntime> FSkewPenalty::create_runtime(const torch::Device p_device)
    {
        const auto runtime = std::make_shared<Runtime>();
        runtime->m_device = p_device;
        runtime->m_penalty_factor = this->m_parameters.m_penalty_factor;
        this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
        return runtime;
    }
} // namespace torchfea::topology
