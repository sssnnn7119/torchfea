#include "bindings/tensor_assembly.h"
#include "model/assembly/reduced_coordinates.h"
#include "solver/static/sensitivity.h"
#include <torch/library.h>
#include <mutex>
#include <unordered_map>

namespace torchfea
{
    namespace
    {
        std::mutex snapshot_mutex;
        int64_t next_id = 0;
        std::unordered_map<int64_t, std::shared_ptr<const Assembly>> snapshots;

        std::shared_ptr<const Assembly> snapshot(int64_t p_id)
        {
            std::lock_guard lock(snapshot_mutex);
            const auto found = snapshots.find(p_id);
            TORCH_CHECK(found != snapshots.end(), "Expired TorchFEA assembly snapshot");
            return found->second;
        }

        void check_inputs(const Assembly &p_assembly, const Tensor &p_gc, const Tensor &p_nodes,
                          const Tensor &p_loads)
        {
            for (const auto &input : {p_gc, p_nodes, p_loads})
                TORCH_CHECK(input.device().is_cpu() && input.scalar_type() == at::kDouble,
                            "Expected CPU float64 model tensors");
            TORCH_CHECK(p_gc.dim() == 1 && p_nodes.dim() == 2 && p_nodes.size(1) == 3 &&
                        p_nodes.size(0) == static_cast<int64_t>(p_assembly.m_instance.m_part->m_nodes.size()) &&
                        p_loads.dim() == 1 && p_loads.numel() == static_cast<int64_t>(p_assembly.m_loads.size()),
                        "Invalid TorchFEA model tensor dimensions");
        }

        Tensor assembly_field(int64_t p_id, bool p_force, const Tensor &p_gc, const Tensor &p_nodes,
                              const Tensor &p_loads)
        {
            const auto assembly = snapshot(p_id);
            check_inputs(*assembly, p_gc, p_nodes, p_loads);
            if (!p_force)
                return ReducedCoordinates(*assembly).displacement(p_gc, p_nodes);

            const bool record = at::GradMode::is_enabled() &&
                                (p_gc.requires_grad() || p_nodes.requires_grad() || p_loads.requires_grad());
            at::AutoGradMode grad(true);
            const auto gc = p_gc.requires_grad() ? p_gc : p_gc.detach().set_requires_grad(true);
            auto force = assembly->assemble_force(gc, p_nodes, p_loads);
            return record ? force : force.detach();
        }

        Tensor bind_equilibrium(int64_t p_id, const Tensor &p_gc, const Tensor &p_nodes, const Tensor &p_loads)
        {
            auto assembly = snapshot(p_id);
            check_inputs(*assembly, p_gc, p_nodes, p_loads);
            return equilibrium(std::move(assembly), p_gc, p_nodes, p_loads);
        }

        Tensor sensitivity(int64_t p_id, int64_t p_design_id, const Tensor &p_gc, const Tensor &p_design,
                           const Tensor &p_objective, const Tensor &p_nodes, const Tensor &p_loads)
        {
            const auto design_assembly = snapshot(p_design_id);
            check_inputs(*design_assembly, p_gc, p_nodes, p_loads);
            return get_sensitivity(*snapshot(p_id), *design_assembly, p_gc, p_design, p_objective, p_nodes, p_loads);
        }

        TORCH_LIBRARY(torchfea, m)
        {
            m.def("assembly_field(int model, bool force, Tensor gc, Tensor nodes, Tensor loads) -> Tensor",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(assembly_field)));
            m.def("equilibrium(int model, Tensor gc, Tensor nodes, Tensor loads) -> Tensor",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(bind_equilibrium)));
            m.def("get_sensitivity(int model, int design_model, Tensor gc, Tensor design, Tensor objective, Tensor nodes, Tensor loads) -> Tensor",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(sensitivity)));
        }
    }

    int64_t share_tensor_assembly(const Assembly &p_assembly)
    {
        auto assembly = std::make_shared<const Assembly>(p_assembly);
        std::lock_guard lock(snapshot_mutex);
        TORCH_CHECK(next_id < INT64_MAX, "TorchFEA assembly snapshot IDs exhausted");
        snapshots.emplace(++next_id, std::move(assembly));
        return next_id;
    }

    void release_tensor_assembly(int64_t p_id)
    {
        std::lock_guard lock(snapshot_mutex);
        snapshots.erase(p_id);
    }
}
