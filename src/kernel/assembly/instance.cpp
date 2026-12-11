#include "assembly/instance.h"

#include "assembly/assembly_runtime.h"

#include <limits>

namespace torchfea
{
    namespace
    {
        /// Evaluates the original exponential of the placement rotation-vector skew matrix.
        ///
        /// @param[in] p_nodes Floating reference coordinates [node,3].
        /// @param[in] p_vector Floating rotation vector [3] in radians.
        /// @return Rotation matrix [3,3], retaining the placement input graph.
        torch::Tensor rotation_matrix(const torch::Tensor &p_nodes, const torch::Tensor &p_vector)
        {
            const auto v = p_vector.to(p_nodes);
            TORCH_CHECK(v.numel() == 3 && v.dim() == 1 && p_vector.is_floating_point(),
                        "Expected a floating rotation vector [3].");
            const auto zero = torch::zeros_like(v[0]);
            const auto skew =
                torch::stack({zero, -v[2], v[1], v[2], zero, -v[0], -v[1], v[0], zero}).reshape({3, 3});
            return torch::linalg_matrix_exp(skew);
        }
    }  // namespace
    Instance::Instance(std::string p_name, InstanceDefinition p_definition,
                       const InstanceParameters &p_parameters)
        : TypedComponent(std::move(p_definition), p_parameters), m_name(std::move(p_name))
    {
    }
    int Instance::get_num_rgc_dofs() const
    {
        const auto &part = this->_get_runtime().m_part;
        TORCH_CHECK(part, "Update the instance before querying its coordinate count.");
        const auto count = part->m_reference_nodes.numel();
        TORCH_CHECK(count <= std::numeric_limits<int>::max(), "Instance coordinate count exceeds int.");
        return static_cast<int>(count);
    }
    const Part &Instance::get_part() const
    {
        const auto &part = this->get_definition().m_part;
        TORCH_CHECK(part, "Provide a part for this instance.");
        return *part;
    }
    std::shared_ptr<const PartRuntime> Instance::get_part_runtime() const
    {
        return this->_get_runtime().m_part;
    }
    torch::Tensor Instance::get_nodes() const
    {
        const at::AutoGradMode guard(true);
        const auto &runtime = this->_get_runtime();
        TORCH_CHECK(runtime.m_part, "Update the instance before querying its placed coordinates.");
        return runtime.m_part->m_reference_nodes.matmul(runtime.m_rotation_matrix.t()) +
               runtime.m_translation;
    }
    torch::Tensor Instance::get_rotation_matrix() const
    {
        const at::AutoGradMode guard(true);
        return this->_get_runtime().m_rotation_matrix.clone();
    }
    torch::Tensor Instance::get_translation() const
    {
        const at::AutoGradMode guard(true);
        return this->_get_runtime().m_translation.clone();
    }
    void Instance::update(const AssemblyRuntime &p_runtime)
    {
        const at::AutoGradMode guard(true);
        const auto &part = this->get_part();
        const auto prepared = part.get_runtime();
        TORCH_CHECK(prepared && prepared->m_reference_nodes.device() == p_runtime.get_device(),
                    "Prepare the part on the assembly runtime device before updating an instance.");
        const auto &placement = this->_get_parameters();
        const auto &nodes = prepared->m_reference_nodes;
        auto rotation = torch::eye(3, nodes.options());
        auto translation = torch::zeros({3}, nodes.options());
        if (placement.m_rotation.defined())
        {
            const auto vector = placement.m_rotation.clone();
            rotation = rotation_matrix(nodes, vector);
        }
        if (placement.m_translation.defined())
        {
            TORCH_CHECK(placement.m_translation.sizes() == at::IntArrayRef{3} &&
                            placement.m_translation.is_floating_point(),
                        "Expected floating translation [3].");
            translation = placement.m_translation.to(nodes).clone();
        }
        this->_get_runtime() = {rotation, translation, prepared, p_runtime.get_rgc_slice(this->m_name).first};
    }
    void Instance::set_required_DoFs(torch::Tensor &p_mask) const
    {
        const auto &runtime = this->_get_runtime();
        auto local_mask = p_mask.slice(0, runtime.m_offset, runtime.m_offset + this->get_num_rgc_dofs());
        for (const auto &block : runtime.m_part->m_elements)
        {
            block->set_required_DoFs(local_mask);
        }
    }
    torch::Tensor Instance::_local_coordinates(const torch::Tensor &p_rgc) const
    {
        const auto &runtime = this->_get_runtime();
        return p_rgc.slice(0, runtime.m_offset, runtime.m_offset + this->get_num_rgc_dofs())
            .reshape({-1, 3})
            .matmul(runtime.m_rotation_matrix)
            .flatten();
    }
    torch::Tensor Instance::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto local = this->_local_coordinates(p_rgc);
        auto energy = torch::zeros({}, p_rgc.options());
        for (const auto &block : this->_get_runtime().m_part->m_elements)
        {
            energy = energy + block->get_potential_energy(local);
        }
        return energy;
    }
    ForceAndTangent Instance::_evaluate(const torch::Tensor &p_rgc, const bool p_tangent) const
    {
        const auto &runtime = this->_get_runtime();
        const auto local = this->_local_coordinates(p_rgc);
        std::vector<torch::Tensor> indices;
        std::vector<torch::Tensor> forces;
        std::vector<torch::Tensor> rows;
        std::vector<torch::Tensor> values;
        for (const auto &block : runtime.m_part->m_elements)
        {
            const auto response = p_tangent ? block->get_force_and_tangent(local)
                                            : ForceAndTangent{block->get_force(local), {}, {}};
            indices.push_back(response.m_force.m_indices + runtime.m_offset);
            forces.push_back(
                response.m_force.m_values.reshape({-1, 3}).matmul(runtime.m_rotation_matrix.t()).flatten());
            if (p_tangent)
            {
                auto tangent = response.m_values;
                if (tangent.numel())
                {
                    const auto &connectivity = block->get_definition().m_elems;
                    tangent = torch::einsum(
                                  "pi,eaibj,qj->eapbq",
                                  {runtime.m_rotation_matrix,
                                   tangent.reshape({static_cast<int64_t>(connectivity.size()),
                                                    static_cast<int64_t>(connectivity.front().size()), 3,
                                                    static_cast<int64_t>(connectivity.front().size()), 3}),
                                   runtime.m_rotation_matrix})
                                  .flatten();
                }
                rows.push_back(response.m_indices + runtime.m_offset);
                values.push_back(tangent);
            }
        }
        const auto empty = p_rgc.slice(0, 0, 0);
        return {{indices.empty() ? empty.to(torch::kLong) : torch::cat(indices),
                 forces.empty() ? empty : torch::cat(forces)},
                rows.empty() ? torch::empty({2, 0}, p_rgc.options().dtype(torch::kLong))
                             : torch::cat(rows, 1),
                values.empty() ? empty : torch::cat(values)};
    }
    ForceContribution Instance::get_force(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, false).m_force;
    }
    ForceAndTangent Instance::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, true);
    }
}  // namespace torchfea
