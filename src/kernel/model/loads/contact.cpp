#include "model/loads/contact.h"
#include "bindings/contact_search.h"
#include "bindings/mesh_builder.h"
#include "model/assembly.h"
#include <ATen/core/grad_mode.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/custom_function.h>
#include <algorithm>
#include <numeric>

namespace torchfea
{
    namespace
    {
        using namespace at::indexing;

        using BatchFunction = std::function<std::vector<Tensor>(at::TensorList)>;

        /// Owns the integration callable after the contact analysis has been released.
        struct SavedBatch : torch::CustomClassHolder
        {
            BatchFunction m_evaluate;

            /// Keeps the deterministic batch computation for recomputation.
            /// @param[in] p_evaluate Integration callable with no references to the analysis.
            explicit SavedBatch(BatchFunction p_evaluate) : m_evaluate(std::move(p_evaluate)) {}
        };

        /// Stores contact batch inputs and recomputes the pair intermediates for differentiation.
        class BatchCheckpoint : public torch::autograd::Function<BatchCheckpoint>
        {
          public:
            /// Evaluates the batch without recording its intermediate tensors.
            /// @param[in,out] p_context Autograd context owning the saved inputs and callback.
            /// @param[in] p_evaluate Contact batch integration callable.
            /// @param[in] p_inputs Tensors consumed by the callable.
            /// @return Integrated batch outputs.
            static std::vector<Tensor> forward(torch::autograd::AutogradContext *p_context,
                                               BatchFunction p_evaluate, at::TensorList p_inputs)
            {
                const auto batch = c10::make_intrusive<SavedBatch>(std::move(p_evaluate));
                p_context->saved_data["batch"] = c10::IValue::make_capsule(batch);
                p_context->set_materialize_grads(false);
                p_context->save_for_backward(p_inputs.vec());
                return batch->m_evaluate(p_inputs);
            }

            /// Recomputes the pair response and differentiates the requested batch outputs.
            /// @param[in,out] p_context Autograd context containing the saved batch.
            /// @param[in] p_seeds Derivatives associated with the requested outputs.
            /// @return Gradients in forward argument order, including the empty callable gradient.
            static std::vector<Tensor> backward(torch::autograd::AutogradContext *p_context,
                                                const std::vector<Tensor> &p_seeds)
            {
                const bool create_graph = at::GradMode::is_enabled();
                const at::AutoGradMode enable_grad(true);
                auto inputs = p_context->get_saved_variables();
                std::vector<Tensor> differentiable_inputs;
                std::vector<size_t> input_positions;
                for (size_t index = 0; index < inputs.size(); ++index)
                    if (inputs[index].requires_grad() && p_context->needs_input_grad(index))
                    {
                        // Distinct view nodes keep partial derivatives separate when a surface
                        // or its integration weights appear at both endpoints of self-contact.
                        inputs[index] = inputs[index].view_as(inputs[index]);
                        differentiable_inputs.push_back(inputs[index]);
                        input_positions.push_back(index + 1);
                    }
                    else if (!create_graph)
                        inputs[index] = inputs[index].detach();
                std::vector<Tensor> gradients(inputs.size() + 1);
                if (differentiable_inputs.empty())
                    return gradients;

                const auto saved = p_context->saved_data.at("batch").toCapsule();
                const auto outputs = static_cast<const SavedBatch &>(*saved).m_evaluate(inputs);
                std::vector<Tensor> seeded_outputs, seeds;
                for (size_t index = 0; index < outputs.size(); ++index)
                    if (p_seeds[index].defined() && outputs[index].requires_grad())
                    {
                        seeded_outputs.push_back(outputs[index]);
                        seeds.push_back(p_seeds[index]);
                    }
                if (!seeded_outputs.empty())
                {
                    const auto partials = torch::autograd::grad(seeded_outputs, differentiable_inputs, seeds,
                                                                create_graph, create_graph, true);
                    for (size_t index = 0; index < partials.size(); ++index)
                        gradients[input_positions[index]] = partials[index];
                }
                return gradients;
            }
        };

        /// Checkpoints only batches with differentiable inputs.
        /// @param[in] p_evaluate Operation that evaluates one contact batch.
        /// @param[in] p_inputs Tensors consumed by the operation.
        /// @return Batch outputs with an autograd recomputation rule when required.
        std::vector<Tensor> checkpoint_batch(BatchFunction p_evaluate, at::TensorList p_inputs)
        {
            if (at::GradMode::is_enabled() && std::ranges::any_of(p_inputs, [](const Tensor &p_input) {
                    return p_input.requires_grad();
                }))
                return BatchCheckpoint::apply(std::move(p_evaluate), p_inputs);
            return p_evaluate(p_inputs);
        }

        /// Evaluates the contact penalty's quintic ramp.
        /// @param[in] p_t Ramp coordinate clipped to [0, 1].
        /// @return Quintic value.
        Tensor _smooth_step(const Tensor &p_t)
        {
            return p_t.pow(3) * (6 * p_t.square() - 15 * p_t + 10);
        }

        /// Differentiates the ramp for a decreasing coordinate of the given scale.
        /// @param[in] p_t Clipped ramp coordinate.
        /// @param[in] p_scale Width of the interval before normalization.
        /// @return First and second derivatives, zero outside the transition.
        std::pair<Tensor, Tensor> _smooth_derivatives(const Tensor &p_t, const Tensor &p_scale)
        {
            const auto active = p_t.gt(0) & p_t.lt(1);
            const auto zero = at::zeros_like(p_t);
            return {at::where(active, -30 * p_t.square() * (p_t - 1).square() / p_scale, zero),
                    at::where(active, 60 * p_t * (p_t - 1) * (2 * p_t - 1) / p_scale.square(), zero)};
        }

        /// Expands row and column indices of one dense contact tangent block.
        /// @param[in] p_rows Force indices in pair and local component order.
        /// @param[in] p_columns Displacement indices in pair and local component order.
        /// @return Two COO index rows.
        Tensor _coo_block(const Tensor &p_rows, const Tensor &p_columns)
        {
            const std::array shape{p_rows.size(0), p_rows.size(1), p_columns.size(1)};
            return at::stack({p_rows.unsqueeze(2).expand(shape), p_columns.unsqueeze(1).expand(shape)}).reshape({2, -1});
        }
    } // namespace

    ContactBase::ContactBase(Tensor p_parameters, double p_mesh_size, int64_t p_pair_batch_size)
        : BaseLoad(std::move(p_parameters)), m_mesh_size(p_mesh_size), m_pair_batch_size(p_pair_batch_size)
    {
        TORCH_CHECK_VALUE(p_pair_batch_size > 0, "pair_batch_size must be a positive integer");
    }

    void ContactBase::validate_target(const PlacedMesh &p_part, size_t) const
    {
        const auto first = p_part.table_name(this->m_instance_name1, this->m_surface_name1);
        const auto second = p_part.table_name(this->m_instance_name2, this->m_surface_name2);
        TORCH_CHECK_VALUE(p_part.m_surface_cells.contains(first) && p_part.m_surface_cells.contains(second),
                          "Unknown contact surface");
        TORCH_CHECK_VALUE(!p_part.m_surface_cells.at(first).empty() && !p_part.m_surface_cells.at(second).empty(),
                          "Contact requires a surface element group on both placements");
    }

    void ContactBase::mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const
    {
        const auto &first = p_part.m_surface_cells.at(p_part.table_name(this->m_instance_name1, this->m_surface_name1));
        const auto &second = p_part.m_surface_cells.at(p_part.table_name(this->m_instance_name2, this->m_surface_name2));
        for (const auto node : first.begin()->second)
            std::fill_n(p_active.begin() + 3 * node, 3, true);
        if (!this->m_is_self_contact)
            for (const auto node : second.begin()->second)
                std::fill_n(p_active.begin() + 3 * node, 3, true);
    }

    void ContactBase::initialize(const Assembly &p_assembly)
    {
        const auto &part = p_assembly.placed_mesh();
        const auto &nodes = p_assembly.reference_nodes();
        this->m_RGC_index1 = p_assembly.instance_RGC_index(this->m_instance_name1);
        this->m_RGC_index2 = p_assembly.instance_RGC_index(this->m_instance_name2);
        this->m_start1 = p_assembly.index_start(this->m_RGC_index1);
        this->m_start2 = p_assembly.index_start(this->m_RGC_index2);
        this->m_initial1 = nodes.narrow(0, this->m_start1 / 3, (p_assembly.index_start(this->m_RGC_index1 + 1) - this->m_start1) / 3);
        this->m_initial2 = nodes.narrow(0, this->m_start2 / 3, (p_assembly.index_start(this->m_RGC_index2 + 1) - this->m_start2) / 3);
        const auto initialize_surface = [&](std::optional<BaseSurface> &p_surface, const std::string &p_instance_name,
                                            const std::string &p_surface_name, const Tensor &p_initial, int64_t p_start) {
            const auto &groups = part.m_surface_cells.at(part.table_name(p_instance_name, p_surface_name));
            const auto &[width, indices] = *groups.begin();
            const auto elems = at::tensor(indices, at::kLong).view({-1, width}).to(nodes.device()) - p_start / 3;
            p_surface.emplace(reference_surface(torchfea::surface_name(width)));
            p_surface->initialize(elems, p_initial);
        };
        initialize_surface(this->m_surface_element1, this->m_instance_name1, this->m_surface_name1, this->m_initial1, this->m_start1);
        initialize_surface(this->m_surface_element2, this->m_instance_name2, this->m_surface_name2, this->m_initial2, this->m_start2);
    }

    Serializable::Fields ContactBase::_serialize() const
    {
        auto fields = this->BaseLoad::_serialize();
        fields.emplace("instance_name1", this->m_instance_name1);
        fields.emplace("instance_name2", this->m_instance_name2);
        fields.emplace("surface_name1", this->m_surface_name1);
        fields.emplace("surface_name2", this->m_surface_name2);
        fields.emplace("mesh_size", this->m_mesh_size);
        fields.emplace("pair_batch_size", this->m_pair_batch_size);
        return fields;
    }

    Tensor ContactBase::_filter_point_pairs(const Tensor &p_y1, const Tensor &p_y2, double p_max_search_length_ratio) const
    {
        const at::NoGradGuard no_grad;
        const double radius = p_max_search_length_ratio * this->m_parameters[4].item<double>() + this->m_mesh_size;
        const auto mid1 = this->m_surface_element1->gaussian_points_position(p_y1).mean(0).cpu().contiguous();
        const auto mid2 = this->m_is_self_contact ? mid1 : this->m_surface_element2->gaussian_points_position(p_y2).mean(0).cpu().contiguous();
        return query_contact_pairs(mid1, mid2, radius, this->m_is_self_contact).to(p_y1.device());
    }

    int64_t ContactBase::_value_batch_size() const
    {
        const auto gauss_pairs = this->m_surface_element1->m_gaussian_weight.numel() * this->m_surface_element2->m_gaussian_weight.numel();
        return std::min<int64_t>(65536, std::max<int64_t>(1, 262144 / gauss_pairs));
    }

    std::array<Tensor, 2> ContactBase::_reference_weights() const
    {
        return {this->m_surface_element1->m_det_Jacobian * this->m_surface_element1->m_gaussian_weight.unsqueeze(1),
                this->m_surface_element2->m_det_Jacobian * this->m_surface_element2->m_gaussian_weight.unsqueeze(1)};
    }

    int64_t ContactBase::_batch_size() const
    {
        const auto gauss_pairs = this->m_surface_element1->m_gaussian_weight.numel() * this->m_surface_element2->m_gaussian_weight.numel();
        return std::min(this->m_pair_batch_size, std::max<int64_t>(1, 4096 / gauss_pairs));
    }

    std::tuple<Tensor, Tensor, Tensor> ContactBase::_configuration(at::TensorList p_RGC) const
    {
        const auto y1 = this->m_initial1 + p_RGC.at(this->m_RGC_index1);
        const auto y2 = this->m_is_self_contact ? y1 : this->m_initial2 + p_RGC.at(this->m_RGC_index2);
        return {y1, y2, this->_filter_point_pairs(y1, y2)};
    }

    Tensor ContactBase::_active_pairs(const Tensor &p_y1, const Tensor &p_y2, const Tensor &p_pairs,
                                     const std::array<Tensor, 2> &p_weights) const
    {
        const at::NoGradGuard no_grad;
        const auto first = ContactBase::_surface_values(*this->m_surface_element1, p_y1);
        const auto second = this->m_is_self_contact ? first : ContactBase::_surface_values(*this->m_surface_element2, p_y2);
        const double threshold = this->m_is_self_contact ? 1e-12 : 0.;
        std::vector<Tensor> active;
        for (const auto &batch : p_pairs.split(this->_value_batch_size(), 1))
        {
            const auto value = ContactBase::_pair_values(first, second, batch, this->m_parameters, p_weights);
            const auto penalty = (value.m_f * value.m_g * value.m_h * value.m_weight).sum({0, 1});
            active.push_back(batch.index({Slice(), penalty.gt(threshold)}));
        }
        return active.empty() ? p_pairs : at::cat(active, 1);
    }

    ContactBase::_SurfaceValues ContactBase::_surface_values(const BaseSurface &p_surface, const Tensor &p_nodes,
                                                              const Tensor &p_elements)
    {
        const auto connectivity = p_elements.defined() ? p_surface.m_elems.index_select(0, p_elements) : p_surface.m_elems;
        const auto element_nodes = p_nodes.index({connectivity});
        const auto &[shape, derivative] = p_surface.m_shape_function_gaussian;
        const auto position = at::einsum("ga,eai->gei", {shape, element_nodes});
        const auto tangent = at::einsum("gma,eai->gemi", {derivative, element_nodes});
        const auto normal = at::cross(tangent.select(2, 0), tangent.select(2, 1), -1);
        return {position, normal / normal.norm(2, -1, true)};
    }

    std::pair<Tensor, Tensor> ContactBase::_surface_derivatives(const BaseSurface &p_surface, const Tensor &p_nodes,
                                                               const Tensor &p_elements, bool p_second)
    {
        const auto &[shape, derivative] = p_surface.m_shape_function_gaussian;
        const auto tangent = at::einsum("gma,eai->gemi",
                                        {derivative, p_nodes.index({p_surface.m_elems.index_select(0, p_elements)})});
        const auto normal = at::cross(tangent.select(2, 0), tangent.select(2, 1), -1);
        const auto length = normal.norm(2, -1);
        const auto n = normal / length.unsqueeze(-1);
        const auto eye = at::eye(3, p_nodes.options());
        const auto epsilon = at::cross(eye.unsqueeze(1).expand({3, 3, 3}), eye.unsqueeze(0).expand({3, 3, 3}), 2);
        const auto cross_j = at::einsum("ijl,geja->geial", {
            epsilon, at::einsum("gei,ga->geia", {tangent.select(2, 0), derivative.select(1, 1)}) -
                     at::einsum("gei,ga->geia", {tangent.select(2, 1), derivative.select(1, 0)})}).flatten(-2);
        const auto normalize_j = (eye - n.unsqueeze(-1) * n.unsqueeze(-2)) / length.unsqueeze(-1).unsqueeze(-1);
        const auto normal_j = normalize_j.matmul(cross_j);
        const auto position_j = at::einsum("ga,ij->giaj", {shape, eye}).flatten(-2);
        const auto J = at::cat({position_j.unsqueeze(1).expand({-1, p_elements.numel(), -1, -1}), normal_j}, 2);
        if (!p_second)
            return {J, {}};

        const auto cross_h = at::einsum("ipl,gab->gialbp", {
            epsilon, at::einsum("gb,ga->gab", {derivative.select(1, 0), derivative.select(1, 1)}) -
                     at::einsum("ga,gb->gab", {derivative.select(1, 0), derivative.select(1, 1)})})
                                 .reshape({shape.size(0), 3, J.size(-1), J.size(-1)});
        const auto normalize_h = (-at::einsum("ij,gek->geijk", {eye, n}) -
                                  at::einsum("ik,gej->geijk", {eye, n}) -
                                  at::einsum("jk,gei->geijk", {eye, n}) +
                                  3 * at::einsum("gei,gej,gek->geijk", {n, n, n})) /
                                 length.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).square();
        const auto normal_h = at::einsum("geijk,geja,gekb->geiab", {normalize_h, cross_j, cross_j}) +
                              at::einsum("geij,gjab->geiab", {normalize_j, cross_h});
        return {J, normal_h};
    }

    ContactBase::_PairValues ContactBase::_pair_values(const _SurfaceValues &p_first, const _SurfaceValues &p_second,
                                                       const Tensor &p_pairs, const Tensor &p_parameters,
                                                       const std::array<Tensor, 2> &p_weights, const Tensor &p_value_pairs)
    {
        const auto &selection = p_value_pairs.defined() ? p_value_pairs : p_pairs;
        const auto delta = p_first.m_position.index_select(1, selection[0]).unsqueeze(1) -
                           p_second.m_position.index_select(1, selection[1]).unsqueeze(0);
        const auto n1 = p_first.m_normal.index_select(1, selection[0]).unsqueeze(1);
        const auto n2 = p_second.m_normal.index_select(1, selection[1]).unsqueeze(0);
        const auto distance = delta.norm(2, -1);
        const auto angle_step = ((p_parameters[2] - (n1 * n2).sum(-1)) / (p_parameters[2] - p_parameters[3])).clamp(0, 1);
        const auto distance_step = ((p_parameters[4] - distance) / (p_parameters[5] * p_parameters[4])).clamp(0, 1);
        const auto g = at::exp(((n1 - n2) * delta).sum(-1) * p_parameters[1] / 2) * p_parameters[0];
        const auto weight1 = p_weights[0].index_select(1, p_pairs[0]);
        const auto weight2 = p_weights[1].index_select(1, p_pairs[1]);
        return {delta, n1, n2, distance, angle_step, distance_step, _smooth_step(angle_step), g,
                _smooth_step(distance_step), weight1.unsqueeze(1) * weight2.unsqueeze(0)};
    }

    std::pair<Tensor, Tensor> ContactBase::_pair_derivatives(const _PairValues &p_value, const Tensor &p_parameters,
                                                           bool p_second)
    {
        const auto &[a, b, c, distance, angle_step, distance_step, f, g, h, w] = p_value;
        const auto zeros = at::zeros_like(a);
        const auto unit = a / distance.unsqueeze(-1);
        const auto d_j = at::cat({(b - c).expand_as(a) / 2, a / 2, -a / 2}, -1);
        const auto m_j = at::cat({zeros, c.expand_as(a), b.expand_as(a)}, -1);
        const auto l_j = at::cat({unit, zeros, zeros}, -1);
        const auto j = at::stack({d_j, m_j, l_j}, -2);
        const auto [fd, fdd] = _smooth_derivatives(angle_step, p_parameters[2] - p_parameters[3]);
        const auto [hd, hdd] = _smooth_derivatives(distance_step, p_parameters[5] * p_parameters[4]);
        const auto gd = p_parameters[1] * g;
        const auto scalar_j = at::stack({gd * f * h, g * fd * h, g * f * hd}, -1) * w.unsqueeze(-1);
        const auto gradient = scalar_j.unsqueeze(-2).matmul(j).squeeze(-2);
        if (!p_second)
            return {gradient, {}};
        const auto dm = gd * fd * h;
        const auto dl = gd * f * hd;
        const auto ml = g * fd * hd;
        const auto scalar_h = at::stack({
            at::stack({p_parameters[1].square() * g * f * h, dm, dl}, -1),
            at::stack({dm, g * fdd * h, ml}, -1),
            at::stack({dl, ml, g * f * hdd}, -1)}, -2) * w.unsqueeze(-1).unsqueeze(-1);
        auto hessian = j.transpose(-2, -1).matmul(scalar_h).matmul(j);
        const auto eye = at::eye(3, a.options());
        const auto d_cross = scalar_j.select(-1, 0).unsqueeze(-1).unsqueeze(-1) * eye / 2;
        const auto m_cross = scalar_j.select(-1, 1).unsqueeze(-1).unsqueeze(-1) * eye;
        const auto l_hessian = (eye - unit.unsqueeze(-1) * unit.unsqueeze(-2)) /
                               distance.unsqueeze(-1).unsqueeze(-1);
        hessian.index({Ellipsis, Slice(0, 3), Slice(0, 3)}).add_(
            scalar_j.select(-1, 2).unsqueeze(-1).unsqueeze(-1) * l_hessian);
        hessian.index({Ellipsis, Slice(0, 3), Slice(3, 6)}).add_(d_cross);
        hessian.index({Ellipsis, Slice(3, 6), Slice(0, 3)}).add_(d_cross);
        hessian.index({Ellipsis, Slice(0, 3), Slice(6, 9)}).sub_(d_cross);
        hessian.index({Ellipsis, Slice(6, 9), Slice(0, 3)}).sub_(d_cross);
        hessian.index({Ellipsis, Slice(3, 6), Slice(6, 9)}).add_(m_cross);
        hessian.index({Ellipsis, Slice(6, 9), Slice(3, 6)}).add_(m_cross);
        return {gradient, hessian};
    }

    std::vector<Tensor> ContactBase::_batch_values(const std::array<BaseSurface, 2> &p_surfaces,
                                                  const Tensor &p_y1, const Tensor &p_y2, const Tensor &p_pairs,
                                                  const Tensor &p_parameters, const std::array<Tensor, 2> &p_weights,
                                                  bool p_second_order)
    {
        const auto [elements1, inverse1, count1] = at::_unique2(p_pairs[0], true, true, false);
        const auto [elements2, inverse2, count2] = at::_unique2(p_pairs[1], true, true, false);
        const auto first = ContactBase::_surface_values(p_surfaces[0], p_y1, elements1);
        const auto second = ContactBase::_surface_values(p_surfaces[1], p_y2, elements2);
        const auto value = ContactBase::_pair_values(first, second, p_pairs, p_parameters, p_weights, at::stack({inverse1, inverse2}));
        const auto [gradient, hessian] = ContactBase::_pair_derivatives(value, p_parameters, p_second_order);
        const auto [j1, h1] = ContactBase::_surface_derivatives(p_surfaces[0], p_y1, elements1, p_second_order);
        const auto [j2, h2] = ContactBase::_surface_derivatives(p_surfaces[1], p_y2, elements2, p_second_order);
        const auto first_j = j1.index_select(1, inverse1);
        const auto second_j = j2.index_select(1, inverse2);
        const auto a = at::cat({first_j.narrow(2, 0, 3), first_j.narrow(2, 3, 3),
                                at::zeros_like(first_j.narrow(2, 0, 3))}, 2);
        const auto b = at::cat({-second_j.narrow(2, 0, 3), at::zeros_like(second_j.narrow(2, 0, 3)),
                                second_j.narrow(2, 3, 3)}, 2);
        const auto f1 = at::einsum("gpi,gpia->pa", {gradient.sum(1), a});
        const auto f2 = at::einsum("Gpi,Gpia->pa", {gradient.sum(0), b});
        if (!p_second_order)
            return {-f1, -f2};
        const auto k00 = at::einsum("gpij,gpia,gpjb->pab", {hessian.sum(1), a, a}) +
                         at::einsum("gpi,gpiab->pab", {gradient.sum(1).narrow(-1, 3, 3), h1.index_select(1, inverse1)});
        const auto k01 = at::einsum("gGpij,gpia,Gpjb->pab", {hessian, a, b});
        const auto k11 = at::einsum("Gpij,Gpia,Gpjb->pab", {hessian.sum(0), b, b}) +
                         at::einsum("Gpi,Gpiab->pab", {gradient.sum(0).narrow(-1, 6, 3), h2.index_select(1, inverse2)});
        return {-f1, -f2, -k00, -k01, -k11};
    }

    Tensor ContactBase::_energy_values(const _SurfaceValues &p_first, const _SurfaceValues &p_second,
                                      const Tensor &p_pairs, const Tensor &p_parameters,
                                      const std::array<Tensor, 2> &p_weights)
    {
        const auto value = ContactBase::_pair_values(p_first, p_second, p_pairs, p_parameters, p_weights);
        return -(value.m_f * value.m_g * value.m_h * value.m_weight).sum();
    }

    Tensor ContactBase::_get_potential_energy(at::TensorList p_RGC) const
    {
        const auto [y1, y2, pairs] = this->_configuration(p_RGC);
        auto energy = (y1.sum() + y2.sum() + this->m_parameters.sum()) * 0;
        if (pairs.size(1) == 0)
            return energy;
        const auto first = ContactBase::_surface_values(*this->m_surface_element1, y1);
        const auto second = this->m_is_self_contact ? first : ContactBase::_surface_values(*this->m_surface_element2, y2);
        const auto weights = this->_reference_weights();
        for (const auto &batch : pairs.split(this->_value_batch_size(), 1))
        {
            const std::array inputs{first.m_position, first.m_normal, second.m_position, second.m_normal, batch,
                                    this->m_parameters, weights[0], weights[1]};
            energy = energy + checkpoint_batch([](at::TensorList p_inputs) {
                return std::vector<Tensor>{ContactBase::_energy_values({p_inputs[0], p_inputs[1]}, {p_inputs[2], p_inputs[3]},
                                                           p_inputs[4], p_inputs[5], {p_inputs[6], p_inputs[7]})};
            }, inputs).front();
        }
        return energy;
    }

    std::vector<Tensor> ContactBase::_get_stiffness(at::TensorList p_RGC, bool p_if_onlyforce) const
    {
        const auto [y1, y2, candidates] = this->_configuration(p_RGC);
        const auto weights = this->_reference_weights();
        const auto pairs = this->_active_pairs(y1, y2, candidates, weights);
        if (pairs.size(1) == 0)
        {
            const auto indices = p_RGC.at(this->m_RGC_index1).new_empty({0}, y1.options().dtype(at::kLong));
            const auto values = y1.flatten().narrow(0, 0, 0) + this->m_parameters.sum() * 0;
            if (p_if_onlyforce)
                return {indices, values};
            return {indices, values, indices.reshape({2, 0}), values};
        }
        const auto components = at::arange(3, pairs.options());
        std::array surfaces{*this->m_surface_element1, *this->m_surface_element2};
        // Weights are explicit differentiable inputs. Keep only interpolation in the callable.
        for (auto &surface : surfaces)
            surface.m_det_Jacobian = Tensor{};
        std::vector<Tensor> force_indices, force_values, tangent_indices, tangent_values;
        for (const auto &batch : pairs.split(this->_batch_size(), 1))
        {
            const std::array inputs{y1, y2, batch, this->m_parameters, weights[0], weights[1]};
            const auto response = checkpoint_batch([surfaces, p_if_onlyforce](at::TensorList p_inputs) {
                return ContactBase::_batch_values(surfaces, p_inputs[0], p_inputs[1], p_inputs[2], p_inputs[3],
                                     {p_inputs[4], p_inputs[5]}, !p_if_onlyforce);
            }, inputs);
            const auto dofs1 = (this->m_surface_element1->m_elems.index_select(0, batch[0]).unsqueeze(-1) * 3 +
                                components + this->m_start1).flatten(1);
            const auto dofs2 = (this->m_surface_element2->m_elems.index_select(0, batch[1]).unsqueeze(-1) * 3 +
                                components + this->m_start2).flatten(1);
            force_indices.push_back(dofs1.flatten());
            force_indices.push_back(dofs2.flatten());
            force_values.push_back(response[0].flatten());
            force_values.push_back(response[1].flatten());
            if (!p_if_onlyforce)
            {
                tangent_indices.push_back(_coo_block(dofs1, dofs1));
                tangent_indices.push_back(_coo_block(dofs1, dofs2));
                tangent_indices.push_back(_coo_block(dofs2, dofs1));
                tangent_indices.push_back(_coo_block(dofs2, dofs2));
                tangent_values.push_back(response[2].flatten());
                tangent_values.push_back(response[3].flatten());
                tangent_values.push_back(response[3].transpose(-2, -1).flatten());
                tangent_values.push_back(response[4].flatten());
            }
        }
        if (p_if_onlyforce)
            return {at::cat(force_indices), at::cat(force_values)};
        return {at::cat(force_indices), at::cat(force_values), at::cat(tangent_indices, 1), at::cat(tangent_values)};
    }

    Contact::Contact(std::string p_instance_name1, std::string p_instance_name2, std::string p_surface_name1,
                     std::string p_surface_name2, Tensor p_parameters, double p_mesh_size, int64_t p_pair_batch_size)
        : ContactBase(std::move(p_parameters), p_mesh_size, p_pair_batch_size)
    {
        this->m_instance_name1 = std::move(p_instance_name1);
        this->m_instance_name2 = std::move(p_instance_name2);
        this->m_surface_name1 = std::move(p_surface_name1);
        this->m_surface_name2 = std::move(p_surface_name2);
        this->m_is_self_contact = false;
    }

    ContactSelf::ContactSelf(std::string p_instance_name, std::string p_surface_name, double p_ignore_min_normal,
                             double p_ignore_max_normal, double p_initial_detact_ratio, Tensor p_parameters,
                             double p_mesh_size, int64_t p_pair_batch_size)
        : ContactBase(std::move(p_parameters), p_mesh_size, p_pair_batch_size), m_ignore_min_normal(p_ignore_min_normal),
          m_ignore_max_normal(p_ignore_max_normal), m_initial_detact_ratio(p_initial_detact_ratio)
    {
        this->m_instance_name1 = this->m_instance_name2 = std::move(p_instance_name);
        this->m_surface_name1 = this->m_surface_name2 = std::move(p_surface_name);
        this->m_is_self_contact = true;
    }

    Serializable::Fields ContactSelf::_serialize() const
    {
        auto fields = this->ContactBase::_serialize();
        fields.emplace("_ignore_min_normal", this->m_ignore_min_normal);
        fields.emplace("_ignore_max_normal", this->m_ignore_max_normal);
        fields.emplace("_initial_detact_ratio", this->m_initial_detact_ratio);
        return fields;
    }

    Tensor ContactSelf::_filter_point_pairs(const Tensor &p_y1, const Tensor &, double) const
    {
        const at::NoGradGuard no_grad;
        const auto pairs = this->ContactBase::_filter_point_pairs(p_y1, p_y1, this->m_initial_detact_ratio);
        const auto position = this->m_surface_element1->gaussian_points_position(this->m_initial1);
        const auto normal_weighted = this->m_surface_element1->get_gaussian_normal(this->m_initial1);
        const auto normal = normal_weighted / normal_weighted.norm(2, -1, true);
        std::vector<Tensor> kept;
        for (const auto &batch : pairs.split(this->_value_batch_size(), 1))
        {
            const auto delta = position.index({Slice(), batch[0]}).unsqueeze(1) -
                               position.index({Slice(), batch[1]}).unsqueeze(0);
            const auto dm = normal.index({Slice(), batch[0]}).unsqueeze(1) -
                            normal.index({Slice(), batch[1]}).unsqueeze(0);
            auto direction = delta / delta.norm(2, -1, true);
            direction = direction / direction.norm(2, -1, true);
            const auto t = (-(dm * direction).sum(-1) - this->m_ignore_min_normal) /
                           (this->m_ignore_max_normal - this->m_ignore_min_normal);
            const auto clipped = t.clamp(0, 1);
            const auto ratio = 6 * clipped.pow(5) - 15 * clipped.pow(4) + 10 * clipped.pow(3);
            kept.push_back(batch.index({Slice(), ratio.sum({0, 1}).gt(0)}));
        }
        return kept.empty() ? pairs : at::cat(kept, 1);
    }
} // namespace torchfea
