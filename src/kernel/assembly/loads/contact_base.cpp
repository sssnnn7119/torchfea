#include "assembly/loads/contact_base.h"

#include "assembly/assembly.h"

#include <ckdtree_decl.h>
#include <torch/autograd.h>
#include <torch/csrc/autograd/custom_function.h>

#include <algorithm>
#include <numeric>
#include <array>

namespace torchfea
{
    using torch::indexing::Ellipsis;
    using torch::indexing::None;
    using torch::indexing::Slice;
    namespace
    {
        // Tensor-only view used both for forward evaluation and checkpoint replay.
        struct SurfaceData
        {
            torch::Tensor m_elems;
            std::array<torch::Tensor, 2> m_shape_function_gaussian;
            torch::Tensor m_gaussian_weight;
            torch::Tensor m_det_Jacobian;
        };

        SurfaceData surface_data(const SurfaceRuntime &p_surface)
        {
            return {p_surface.m_connectivity,
                    {p_surface.m_shape.select(1, 0), p_surface.m_shape.slice(1, 1)},
                    p_surface.m_weights,
                    p_surface.m_det_jacobian.t()};
        }

        // Python _SurfaceValues. Quadrature positions and unit normals have shape [g, e, 3].
        struct SurfaceValues
        {
            torch::Tensor m_position;
            torch::Tensor m_normal;
        };

        SurfaceValues _surface_values(const SurfaceData &p_surface, const torch::Tensor &p_nodes,
                                      const torch::Tensor &p_elements = {})
        {
            const auto connectivity =
                p_elements.defined() ? p_surface.m_elems.index({p_elements}) : p_surface.m_elems;
            const auto element_nodes = p_nodes.index({connectivity});
            const auto position =
                torch::einsum("ga,eai->gei", {p_surface.m_shape_function_gaussian[0], element_nodes});
            const auto tangent =
                torch::einsum("gma,eai->gemi", {p_surface.m_shape_function_gaussian[1], element_nodes});
            const auto normal = torch::linalg_cross(tangent.select(2, 0), tangent.select(2, 1));
            return {position, normal / normal.norm(2, -1, true)};
        }

        // Differentiate selected face positions and unit normals with respect to their nodal coordinates.
        std::pair<torch::Tensor, torch::Tensor> _surface_derivatives(const SurfaceData &p_surface,
                                                                     const torch::Tensor &p_nodes,
                                                                     const torch::Tensor &p_elements,
                                                                     const bool p_second)
        {
            const auto &shape = p_surface.m_shape_function_gaussian[0];
            const auto &derivative = p_surface.m_shape_function_gaussian[1];
            const auto tangent = torch::einsum(
                "gma,eai->gemi", {derivative, p_nodes.index({p_surface.m_elems.index({p_elements})})});
            const auto normal = torch::linalg_cross(tangent.select(2, 0), tangent.select(2, 1));
            const auto length = normal.norm(2, -1);
            const auto n = normal / length.unsqueeze(-1);
            const auto eye = torch::eye(3, p_nodes.options());
            auto epsilon = p_nodes.new_zeros({3, 3, 3});
            epsilon[0][1][2] = 1;
            epsilon[1][2][0] = 1;
            epsilon[2][0][1] = 1;
            epsilon[1][0][2] = -1;
            epsilon[2][1][0] = -1;
            epsilon[0][2][1] = -1;
            const auto cross_j =
                torch::einsum(
                    "ijl,geja->geial",
                    {epsilon, torch::einsum("gei,ga->geia", {tangent.select(2, 0), derivative.select(1, 1)}) -
                                  torch::einsum("gei,ga->geia", {tangent.select(2, 1), derivative.select(1, 0)})})
                    .flatten(-2);
            const auto normalize_j =
                (eye - n.unsqueeze(-1) * n.unsqueeze(-2)) / length.index({Ellipsis, None, None});
            const auto normal_j = normalize_j.matmul(cross_j);
            const auto position_j = torch::einsum("ga,ij->giaj", {shape, eye}).flatten(-2);
            const auto jacobian =
                torch::cat({position_j.unsqueeze(1).expand({-1, p_elements.numel(), -1, -1}), normal_j}, 2);
            if (!p_second)
            {
                return {jacobian, {}};
            }
            const auto cross_h =
                torch::einsum(
                    "ipl,gab->gialbp",
                    {epsilon, torch::einsum("gb,ga->gab", {derivative.select(1, 0), derivative.select(1, 1)}) -
                                  torch::einsum("gb,ga->gab", {derivative.select(1, 1), derivative.select(1, 0)})})
                    .reshape({shape.size(0), 3, jacobian.size(-1), jacobian.size(-1)});
            const auto normalize_h =
                (-torch::einsum("ij,gek->geijk", {eye, n}) - torch::einsum("ik,gej->geijk", {eye, n}) -
                 torch::einsum("jk,gei->geijk", {eye, n}) + 3 * torch::einsum("gei,gej,gek->geijk", {n, n, n})) /
                length.index({Ellipsis, None, None, None}).square();
            auto normal_h = torch::einsum("geijk,geja,gekb->geiab", {normalize_h, cross_j, cross_j});
            normal_h = normal_h + torch::einsum("geij,gjab->geiab", {normalize_j, cross_h});
            return {jacobian, normal_h};
        }

        torch::Tensor _smooth_step(const torch::Tensor &p_t)
        {
            return p_t.pow(3) * (6 * p_t.pow(2) - 15 * p_t + 10);
        }
        std::pair<torch::Tensor, torch::Tensor> _smooth_derivatives(const torch::Tensor &p_t,
                                                                    const torch::Tensor &p_scale)
        {
            const auto active = (p_t > 0) & (p_t < 1);
            const auto first = torch::where(active, -30 * p_t.pow(2) * (p_t - 1).pow(2) / p_scale, 0);
            const auto second = torch::where(active, 60 * p_t * (p_t - 1) * (2 * p_t - 1) / p_scale.pow(2), 0);
            return {first, second};
        }

        // Python _PairValues. Leading axes enumerate first and second Gauss points and element pairs.
        struct PairValues
        {
            torch::Tensor m_delta, m_normal1, m_normal2, m_distance, m_angle_step, m_distance_step, m_f, m_g, m_h,
                m_weight;
            torch::Tensor penalty() const { return this->m_g * this->m_f * this->m_h * this->m_weight; }
        };
        PairValues _pair_values(const SurfaceValues &p_first, const SurfaceValues &p_second,
                                const torch::Tensor &p_pairs, const SurfaceData &p_surface1,
                                const SurfaceData &p_surface2, const torch::Tensor &p_parameters,
                                const torch::Tensor &p_value_pairs = {})
        {
            const auto &selection = p_value_pairs.defined() ? p_value_pairs : p_pairs;
            const auto delta = p_first.m_position.index({Slice(), None, selection[0]}) -
                               p_second.m_position.index({None, Slice(), selection[1]});
            const auto n1 = p_first.m_normal.index({Slice(), None, selection[0]});
            const auto n2 = p_second.m_normal.index({None, Slice(), selection[1]});
            const auto distance = delta.norm(2, -1);
            const auto angle_step =
                ((p_parameters[2] - (n1 * n2).sum(-1)) / (p_parameters[2] - p_parameters[3])).clamp(0, 1);
            const auto distance_step =
                ((p_parameters[4] - distance) / (p_parameters[5] * p_parameters[4])).clamp(0, 1);
            const auto g = torch::exp(((n1 - n2) * delta).sum(-1) / 2 * p_parameters[1]) * p_parameters[0];
            const auto weight1 =
                p_surface1.m_det_Jacobian.index({Slice(), p_pairs[0]}) * p_surface1.m_gaussian_weight.unsqueeze(1);
            const auto weight2 =
                p_surface2.m_det_Jacobian.index({Slice(), p_pairs[1]}) * p_surface2.m_gaussian_weight.unsqueeze(1);
            return {delta,
                    n1,
                    n2,
                    distance,
                    angle_step,
                    distance_step,
                    _smooth_step(angle_step),
                    g,
                    _smooth_step(distance_step),
                    weight1.unsqueeze(1) * weight2.unsqueeze(0)};
        }

        // Differentiate the penalty through separation, normal alignment and distance.
        std::pair<torch::Tensor, torch::Tensor> _pair_derivatives(const PairValues &p_value,
                                                                  const torch::Tensor &p_parameters,
                                                                  const bool p_second)
        {
            const auto &a = p_value.m_delta;
            const auto &b = p_value.m_normal1;
            const auto &c = p_value.m_normal2;
            const auto zeros = torch::zeros_like(a);
            // At coincident points the saturated cutoff has zero first and second derivatives.
            const auto distance = torch::where(p_value.m_distance == 0., 1., p_value.m_distance);
            const auto unit = a / distance.unsqueeze(-1);
            const auto d_j = torch::cat({(b - c).expand_as(a) / 2, a / 2, -a / 2}, -1);
            const auto m_j = torch::cat({zeros, c.expand_as(a), b.expand_as(a)}, -1);
            const auto l_j = torch::cat({unit, zeros, zeros}, -1);
            const auto j = torch::stack({d_j, m_j, l_j}, -2);
            const auto [fd, fdd] = _smooth_derivatives(p_value.m_angle_step, p_parameters[2] - p_parameters[3]);
            const auto [hd, hdd] = _smooth_derivatives(p_value.m_distance_step, p_parameters[5] * p_parameters[4]);
            const auto &f = p_value.m_f;
            const auto &g = p_value.m_g;
            const auto &h = p_value.m_h;
            const auto &w = p_value.m_weight;
            const auto gd = p_parameters[1] * g;
            const auto scalar_j = torch::stack({gd * f * h, g * fd * h, g * f * hd}, -1) * w.unsqueeze(-1);
            const auto gradient = scalar_j.unsqueeze(-2).matmul(j).squeeze(-2);
            if (!p_second)
            {
                return {gradient, {}};
            }
            const auto dm = gd * fd * h;
            const auto dl = gd * f * hd;
            const auto ml = g * fd * hd;
            const auto scalar_h =
                torch::stack({torch::stack({p_parameters[1].pow(2) * g * f * h, dm, dl}, -1),
                              torch::stack({dm, g * fdd * h, ml}, -1), torch::stack({dl, ml, g * f * hdd}, -1)},
                             -2) *
                w.index({Ellipsis, None, None});
            auto hessian = j.transpose(-2, -1).matmul(scalar_h).matmul(j);
            const auto eye = torch::eye(3, a.options());
            const auto d_cross = scalar_j.index({Ellipsis, 0, None, None}) * eye / 2;
            const auto m_cross = scalar_j.index({Ellipsis, 1, None, None}) * eye;
            const auto l_hessian =
                (eye - unit.unsqueeze(-1) * unit.unsqueeze(-2)) / distance.index({Ellipsis, None, None});
            hessian.index_put_({Ellipsis, Slice(0, 3), Slice(0, 3)},
                               hessian.index({Ellipsis, Slice(0, 3), Slice(0, 3)}) +
                                   scalar_j.index({Ellipsis, 2, None, None}) * l_hessian);
            hessian.index_put_({Ellipsis, Slice(0, 3), Slice(3, 6)},
                               hessian.index({Ellipsis, Slice(0, 3), Slice(3, 6)}) + d_cross);
            hessian.index_put_({Ellipsis, Slice(3, 6), Slice(0, 3)},
                               hessian.index({Ellipsis, Slice(3, 6), Slice(0, 3)}) + d_cross);
            hessian.index_put_({Ellipsis, Slice(0, 3), Slice(6, 9)},
                               hessian.index({Ellipsis, Slice(0, 3), Slice(6, 9)}) - d_cross);
            hessian.index_put_({Ellipsis, Slice(6, 9), Slice(0, 3)},
                               hessian.index({Ellipsis, Slice(6, 9), Slice(0, 3)}) - d_cross);
            hessian.index_put_({Ellipsis, Slice(3, 6), Slice(6, 9)},
                               hessian.index({Ellipsis, Slice(3, 6), Slice(6, 9)}) + m_cross);
            hessian.index_put_({Ellipsis, Slice(6, 9), Slice(3, 6)},
                               hessian.index({Ellipsis, Slice(6, 9), Slice(3, 6)}) + m_cross);
            return {gradient, hessian};
        }
        torch::Tensor _coo_block(const torch::Tensor &p_rows, const torch::Tensor &p_columns)
        {
            const std::array shape = {p_rows.size(0), p_rows.size(1), p_columns.size(1)};
            return torch::stack({p_rows.unsqueeze(2).expand(shape), p_columns.unsqueeze(1).expand(shape)})
                .reshape({2, -1});
        }

        // Own the arrays referenced by SciPy's native cKDTree for the duration of a midpoint search.
        class MidpointTree
        {
        public:
            explicit MidpointTree(const torch::Tensor &p_mid)
                : m_data(p_mid.to(torch::kDouble).contiguous()), m_indices(p_mid.size(0))
            {
                if (!this->m_data.isfinite().all().item<bool>())
                {
                    throw std::invalid_argument("Contact midpoint coordinates must be finite.");
                }
                this->m_tree.n = this->m_data.size(0);
                this->m_tree.m = 3;
                this->m_tree.leafsize = 16;
                this->m_tree.raw_data = this->m_data.data_ptr<double>();
                std::iota(this->m_indices.begin(), this->m_indices.end(), intptr_t{0});
                this->m_tree.raw_indices = this->m_indices.data();
                this->m_tree.tree_buffer = &this->m_buffer;
                this->m_maxes = this->m_tree.n ? std::get<0>(this->m_data.max(0)) : this->m_data.new_zeros({3});
                this->m_mins = this->m_tree.n ? std::get<0>(this->m_data.min(0)) : this->m_data.new_zeros({3});
                this->m_tree.raw_maxes = this->m_maxes.data_ptr<double>();
                this->m_tree.raw_mins = this->m_mins.data_ptr<double>();
                const auto maxes = this->m_maxes.clone();
                const auto mins = this->m_mins.clone();
                build_ckdtree(&this->m_tree, 0, this->m_tree.n, maxes.data_ptr<double>(), mins.data_ptr<double>(),
                              1, 1);
                this->m_tree.ctree = this->m_buffer.data();
                this->m_tree.size = this->m_buffer.size();
                for (auto &node : this->m_buffer)
                {
                    if (node.split_dim == -1)
                    {
                        node.less = nullptr;
                        node.greater = nullptr;
                    }
                    else
                    {
                        node.less = this->m_tree.ctree + node._less;
                        node.greater = this->m_tree.ctree + node._greater;
                    }
                }
            }
            MidpointTree(const MidpointTree &) = delete;
            MidpointTree &operator=(const MidpointTree &) = delete;
            const ckdtree &tree() const { return this->m_tree; }

        private:
            torch::Tensor m_data, m_maxes, m_mins;
            std::vector<intptr_t> m_indices;
            std::vector<ckdtreenode> m_buffer;
            ckdtree m_tree{};
        };
        template <class Entry>
        torch::Tensor pair_indices(const std::vector<Entry> &p_entries)
        {
            auto pairs = torch::empty({2, static_cast<int64_t>(p_entries.size())},
                                      torch::TensorOptions().dtype(torch::kLong).device(torch::kCPU));
            auto data = pairs.accessor<int64_t, 2>();
            for (size_t i = 0; i < p_entries.size(); ++i)
            {
                data[0][i] = p_entries[i].i;
                data[1][i] = p_entries[i].j;
            }
            return pairs;
        }
        std::vector<torch::Tensor> contact_batch_values(const torch::Tensor &p_y1, const torch::Tensor &p_y2,
                                                        const torch::Tensor &p_pairs,
                                                        const torch::Tensor &p_parameters,
                                                        const bool p_second_order,
                                                        const SurfaceData &p_surface_element1,
                                                        const SurfaceData &p_surface_element2)
        {
            const auto [elements1, inverse1] = torch::_unique(p_pairs[0], true, true);
            const auto [elements2, inverse2] = torch::_unique(p_pairs[1], true, true);
            const auto first = _surface_values(p_surface_element1, p_y1, elements1);
            const auto second = _surface_values(p_surface_element2, p_y2, elements2);
            const auto value = _pair_values(first, second, p_pairs, p_surface_element1, p_surface_element2,
                                            p_parameters, torch::stack({inverse1, inverse2}));
            const auto [gradient, hessian] = _pair_derivatives(value, p_parameters, p_second_order);
            auto [j1, h1] = _surface_derivatives(p_surface_element1, p_y1, elements1, p_second_order);
            auto [j2, h2] = _surface_derivatives(p_surface_element2, p_y2, elements2, p_second_order);
            j1 = j1.index({Slice(), inverse1});
            j2 = j2.index({Slice(), inverse2});
            const auto a =
                torch::cat({j1.slice(2, 0, 3), j1.slice(2, 3), torch::zeros_like(j1.slice(2, 0, 3))}, 2);
            const auto b =
                torch::cat({-j2.slice(2, 0, 3), torch::zeros_like(j2.slice(2, 0, 3)), j2.slice(2, 3)}, 2);
            const auto f1 = torch::einsum("gpi,gpia->pa", {gradient.sum(1), a});
            const auto f2 = torch::einsum("Gpi,Gpia->pa", {gradient.sum(0), b});
            if (!p_second_order)
            {
                return {-f1, -f2};
            }
            auto k00 = torch::einsum("gpij,gpia,gpjb->pab", {hessian.sum(1), a, a});
            k00 = k00 + torch::einsum("gpi,gpiab->pab",
                                      {gradient.sum(1).slice(-1, 3, 6), h1.index({Slice(), inverse1})});
            const auto k01 = torch::einsum("gGpij,gpia,Gpjb->pab", {hessian, a, b});
            auto k11 = torch::einsum("Gpij,Gpia,Gpjb->pab", {hessian.sum(0), b, b});
            k11 = k11 +
                  torch::einsum("Gpi,Gpiab->pab", {gradient.sum(0).slice(-1, 6), h2.index({Slice(), inverse2})});
            return {-f1, -f2, -k00, -k01, -k11};
        }

        torch::Tensor contact_energy_values(const torch::Tensor &p_position1, const torch::Tensor &p_normal1,
                                            const torch::Tensor &p_position2, const torch::Tensor &p_normal2,
                                            const torch::Tensor &p_pairs, const torch::Tensor &p_parameters,
                                            const SurfaceData &p_surface_element1,
                                            const SurfaceData &p_surface_element2)
        {
            const auto value = _pair_values({p_position1, p_normal1}, {p_position2, p_normal2}, p_pairs,
                                            p_surface_element1, p_surface_element2, p_parameters);
            return -value.penalty().sum();
        }
        // Keep the batch inputs, including both reference-area tensors, alive independently of the model.
        // Backward replays only this batch. Separate identity views give aliased self-contact arguments
        // independent partial derivatives and preserve their common upstream graph for higher derivatives.
        class Checkpoint : public torch::autograd::Function<Checkpoint>
        {
        public:
            enum class Response : int64_t
            {
                Energy,
                Force,
                Tangent
            };
            static std::vector<torch::Tensor> run(const Response p_response,
                                                  std::vector<torch::Tensor> p_arguments,
                                                  const SurfaceData &p_first, const SurfaceData &p_second)
            {
                for (const auto *surface : {&p_first, &p_second})
                {
                    p_arguments.insert(p_arguments.end(), {surface->m_elems, surface->m_shape_function_gaussian[0],
                                                           surface->m_shape_function_gaussian[1],
                                                           surface->m_gaussian_weight, surface->m_det_Jacobian});
                }
                return Checkpoint::apply(p_response, at::TensorList(p_arguments));
            }
            static std::vector<torch::Tensor> forward(torch::autograd::AutogradContext *p_ctx,
                                                      const Response p_response, at::TensorList p_arguments)
            {
                p_ctx->save_for_backward(p_arguments.vec());
                p_ctx->saved_data["response"] = static_cast<int64_t>(p_response);
                p_ctx->set_materialize_grads(false);
                return evaluate(p_response, p_arguments);
            }
            static std::vector<torch::Tensor> backward(torch::autograd::AutogradContext *p_ctx,
                                                       const std::vector<torch::Tensor> &p_grad_outputs)
            {
                const bool create_graph = torch::GradMode::is_enabled();
                const torch::AutoGradMode enable_grad(true);
                auto arguments = p_ctx->get_saved_variables();
                std::vector<torch::Tensor> inputs;
                for (auto &arg : arguments)
                {
                    if (arg.requires_grad())
                    {
                        arg = arg.view_as(arg);
                        inputs.push_back(arg);
                    }
                }
                const auto outputs =
                    evaluate(static_cast<Response>(p_ctx->saved_data.at("response").toInt()), arguments);
                std::vector<torch::Tensor> active_outputs, grad_outputs;
                for (size_t i = 0; i < outputs.size(); ++i)
                {
                    if (outputs[i].requires_grad() && p_grad_outputs[i].defined())
                    {
                        active_outputs.push_back(outputs[i]);
                        grad_outputs.push_back(p_grad_outputs[i]);
                    }
                }
                std::vector<torch::Tensor> gradients(1 + arguments.size());
                if (!active_outputs.empty())
                {
                    const auto partials = torch::autograd::grad(active_outputs, inputs, grad_outputs, create_graph,
                                                                create_graph, true);
                    size_t j = 0;
                    for (size_t i = 0; i < arguments.size(); ++i)
                    {
                        if (arguments[i].requires_grad())
                        {
                            gradients[1 + i] = partials[j++];
                        }
                    }
                }
                return gradients;
            }

        private:
            static SurfaceData surface(at::TensorList p_args)
            {
                SurfaceData result;
                result.m_elems = p_args[0];
                result.m_shape_function_gaussian = {p_args[1], p_args[2]};
                result.m_gaussian_weight = p_args[3];
                result.m_det_Jacobian = p_args[4];
                return result;
            }
            static std::vector<torch::Tensor> evaluate(const Response p_response, at::TensorList p_args)
            {
                constexpr size_t surface_fields = 5;
                const size_t offset = p_args.size() - 2 * surface_fields;
                const auto first = surface(p_args.slice(offset, surface_fields));
                const auto second = surface(p_args.slice(offset + surface_fields, surface_fields));
                if (p_response == Response::Energy)
                {
                    return {contact_energy_values(p_args[0], p_args[1], p_args[2], p_args[3], p_args[4], p_args[5],
                                                  first, second)};
                }
                return contact_batch_values(p_args[0], p_args[1], p_args[2], p_args[3],
                                            p_response == Response::Tangent, first, second);
            }
        };

        torch::Tensor search_pairs(const SurfaceValues &p_first, const SurfaceValues &p_second,
                                   const double p_radius, const bool p_same_group)
        {
            const MidpointTree first(p_first.m_position.mean(0).cpu());
            if (p_same_group)
            {
                std::vector<ordered_pair> pairs;
                query_pairs(&first.tree(), p_radius, 2., 0., &pairs);
                return pair_indices(pairs).to(p_first.m_position.device());
            }
            const MidpointTree second(p_second.m_position.mean(0).cpu());
            std::vector<coo_entry> pairs;
            sparse_distance_matrix(&first.tree(), &second.tree(), 2., p_radius, &pairs);
            return pair_indices(pairs).to(p_first.m_position.device());
        }
    } // namespace

    ContactBaseRuntime::ContactBaseRuntime(const torch::Device p_device,
                                           const std::shared_ptr<const ContactBaseDefinition> &p_definition)
        : BaseLoadRuntime(p_device)
    {
        TORCH_CHECK(p_definition, "Missing contact definition.");
        this->m_mesh_size = p_definition->m_mesh_size;
        this->m_pair_batch_size = p_definition->m_pair_batch_size;
        TORCH_CHECK(this->m_pair_batch_size > 0 && this->m_mesh_size >= 0., "Invalid contact search controls.");
    }

    torch::Tensor ContactBaseRuntime::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        torch::Tensor energy;
        this->_evaluate(p_rgc, false, &energy);
        return energy;
    }

    ForceContribution ContactBaseRuntime::get_force(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, false, nullptr).m_force;
    }

    ForceAndTangent ContactBaseRuntime::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, true, nullptr);
    }

    void ContactBaseRuntime::_set_contact_parameters(const ContactBaseParameters &p_parameters)
    {
        auto values = torch::cat({this->_field(p_parameters.m_penalty_distance_f, 1),
                                  this->_field(p_parameters.m_penalty_factor_f, 1),
                                  this->_field(p_parameters.m_penalty_start_g, 1),
                                  this->_field(p_parameters.m_penalty_end_g, 1),
                                  this->_field(p_parameters.m_penalty_threshold_h, 1),
                                  this->_field(p_parameters.m_penalty_ratio_h, 1)});
        TORCH_CHECK((values.isfinite().all() & (values[2] > values[3]) & (values[4] > 0.) &
                     (values[5] > 0.)).item<bool>(), "Invalid contact angle interval or cutoff distance.");
        this->m_parameter_values = std::move(values);
    }

    ContactBaseRuntime::Side ContactBaseRuntime::_side(const std::string &p_instance,
                                                       const std::string &p_surface) const
    {
        const auto assembly = this->get_assembly_runtime();
        const auto &instance = assembly->get_instance(p_instance);
        const auto part = instance.get_part_runtime();
        const auto &surfaces = part->m_surfaces_runtime.at(p_surface);
        return {instance.get_nodes(), instance.get_rgc_slice().first, {surfaces.begin(), surfaces.end()}};
    }

    ForceAndTangent ContactBaseRuntime::_evaluate(const torch::Tensor &p_rgc, const bool p_tangent,
                                                  torch::Tensor *p_energy) const
    {
        const auto &parameters = this->m_parameter_values;
        TORCH_CHECK(parameters.defined(), "Apply contact parameters before assembly.");
        const auto positions = [&](const Side &p_side)
        { return p_side.m_nodes + p_rgc.narrow(0, p_side.m_offset, p_side.m_nodes.numel()).reshape({-1, 3}); };
        const auto y1 = positions(this->m_first);
        const auto y2 = this->m_self ? y1 : positions(this->m_second);
        const auto zero = (y1.sum() + y2.sum() + parameters.sum()) * 0.;
        if (p_energy)
        {
            *p_energy = zero;
        }
        const auto radius = (this->m_initial_detect_ratio * parameters[4] + this->m_mesh_size).item<double>();
        std::vector<torch::Tensor> force_indices, force_values, tangent_indices, tangent_values;
        for (size_t i = 0; i < this->m_first.m_surfaces_runtime.size(); ++i)
        {
            const auto first_surface = this->m_first.m_surfaces_runtime[i].lock();
            TORCH_CHECK(first_surface, "The first contact surface runtime has expired.");
            const auto &a = *first_surface;
            const auto first = surface_data(a);
            for (size_t j = this->m_self ? i : 0; j < this->m_second.m_surfaces_runtime.size(); ++j)
            {
                const auto second_surface = this->m_second.m_surfaces_runtime[j].lock();
                TORCH_CHECK(second_surface, "The second contact surface runtime has expired.");
                const auto &b = *second_surface;
                const auto second = surface_data(b);
                const bool same = this->m_self && i == j;
                const auto gauss = a.m_weights.numel() * b.m_weights.numel();
                const auto value_batch = std::clamp<int64_t>(262144 / gauss, 1, 65536);
                const auto batch_size = std::clamp<int64_t>(4096 / gauss, 1, this->m_pair_batch_size);
                const bool checkpoint = torch::GradMode::is_enabled() &&
                                        (y1.requires_grad() || y2.requires_grad() || parameters.requires_grad() ||
                                         a.m_det_jacobian.requires_grad() || b.m_det_jacobian.requires_grad());
                SurfaceValues left, right;
                torch::Tensor pairs;
                {
                    // Search and active-set decisions stay outside the differentiable path.
                    const torch::NoGradGuard guard;
                    left = _surface_values(first, y1);
                    right = same ? left : _surface_values(second, y2);
                    const auto candidates = search_pairs(left, right, radius, same);
                    if (!candidates.numel())
                    {
                        continue;
                    }
                    SurfaceValues initial1, initial2;
                    if (this->m_self)
                    {
                        // The initial normal filter is invariant to the shared rigid placement.
                        const auto initial = [](const SurfaceRuntime &p_group)
                        {
                            const auto normals = p_group.m_normals.transpose(0, 1);
                            return SurfaceValues{p_group.m_points.transpose(0, 1), normals / normals.norm(2, -1, true)};
                        };
                        initial1 = initial(a);
                        initial2 = same ? initial1 : initial(b);
                    }
                    std::vector<torch::Tensor> kept;
                    for (auto batch : candidates.split(value_batch, 1))
                    {
                        if (this->m_self)
                        {
                            const auto dm = initial1.m_normal.index({Slice(), None, batch[0]}) -
                                            initial2.m_normal.index({None, Slice(), batch[1]});
                            const auto delta = initial1.m_position.index({Slice(), None, batch[0]}) -
                                               initial2.m_position.index({None, Slice(), batch[1]});
                            const auto direction = delta / delta.norm(2, -1, true).clamp_min(1e-16);
                            const auto t = (-(dm * direction).sum(-1) - this->m_ignore_min_normal) /
                                           (this->m_ignore_max_normal - this->m_ignore_min_normal);
                            batch = batch.index(
                                {Slice(), _smooth_step(t.clamp(0., 1.)).sum(at::IntArrayRef{0, 1}) > 0.});
                        }
                        if (!p_energy && batch.numel())
                        {
                            const auto value = _pair_values(left, right, batch, first, second, parameters);
                            const auto threshold = this->m_self ? 1e-12 : 0.;
                            batch = batch.index({Slice(), value.penalty().sum(at::IntArrayRef{0, 1}) > threshold});
                        }
                        kept.push_back(batch);
                    }
                    pairs = torch::cat(kept, 1);
                }
                if (!pairs.numel())
                {
                    continue;
                }
                if (p_energy)
                {
                    if (checkpoint)
                    {
                        left = _surface_values(first, y1);
                        right = same ? left : _surface_values(second, y2);
                    }
                    for (const auto &batch : pairs.split(value_batch, 1))
                    {
                        const auto energy =
                            checkpoint ? Checkpoint::run(Checkpoint::Response::Energy,
                                                         {left.m_position, left.m_normal, right.m_position,
                                                          right.m_normal, batch, parameters},
                                                         first, second)
                                             .front()
                                       : contact_energy_values(left.m_position, left.m_normal, right.m_position,
                                                               right.m_normal, batch, parameters, first, second);
                        *p_energy = *p_energy + energy;
                    }
                    continue;
                }
                for (const auto &batch : pairs.split(batch_size, 1))
                {
                    const auto response =
                        checkpoint ? Checkpoint::run(p_tangent ? Checkpoint::Response::Tangent
                                                               : Checkpoint::Response::Force,
                                                     {y1, y2, batch, parameters}, first, second)
                                   : contact_batch_values(y1, y2, batch, parameters, p_tangent, first, second);
                    const auto dofs1 = a.m_indices.index_select(0, batch[0]).flatten(1) + this->m_first.m_offset;
                    const auto dofs2 = b.m_indices.index_select(0, batch[1]).flatten(1) + this->m_second.m_offset;
                    force_indices.insert(force_indices.end(), {dofs1.flatten(), dofs2.flatten()});
                    force_values.insert(force_values.end(), {response[0].flatten(), response[1].flatten()});
                    if (p_tangent)
                    {
                        tangent_indices.insert(tangent_indices.end(),
                                               {_coo_block(dofs1, dofs1), _coo_block(dofs1, dofs2),
                                                _coo_block(dofs2, dofs1), _coo_block(dofs2, dofs2)});
                        tangent_values.insert(tangent_values.end(),
                                              {response[2].flatten(), response[3].flatten(),
                                               response[3].transpose(-2, -1).flatten(), response[4].flatten()});
                    }
                }
            }
        }
        if (p_energy)
        {
            return {};
        }
        if (force_indices.empty())
        {
            const auto empty = torch::empty({0}, p_rgc.options().dtype(torch::kLong));
            const auto values = p_rgc.new_empty({0}) + zero;
            return {{empty, values}, empty.reshape({2, 0}), values};
        }
        const ForceContribution force{torch::cat(force_indices), torch::cat(force_values)};
        if (!p_tangent)
        {
            return {force, {}, {}};
        }
        return {force, torch::cat(tangent_indices, 1), torch::cat(tangent_values)};
    }
} // namespace torchfea
