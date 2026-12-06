#include "bindings/tensor_assembly.h"
#include "model/constraints/execution_plan.h"
#include "model/assembly/reduced_coordinates.h"
#include "model/elements/reference_cell.h"
#include "solver/dynamic/explicit.h"
#include "solver/dynamic/implicit.h"
#include "model/assembly/energy_term.h"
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

        /// Evaluates the requested field on the assembly snapshot.
        ///
        /// @param[in] p_id Handle identifying a registered assembly snapshot.
        /// @param[in] p_force Force.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_nodes Nodal coordinates in mesh order.
        /// @param[in] p_loads Load parameters in native assembly order.
        /// @return Requested field on the assembly snapshot.
        Tensor assembly_field(int64_t p_id, bool p_force, const Tensor &p_gc, const Tensor &p_nodes,
                              const Tensor &p_loads)
        {
            const auto assembly = get_tensor_assembly(p_id);
            check_assembly_inputs(*assembly, p_gc, p_nodes, p_loads);
            if (!p_force)
                return ReducedCoordinates(*assembly).displacement(p_gc, p_nodes);

            const bool record = at::GradMode::is_enabled() &&
                                (p_gc.requires_grad() || p_nodes.requires_grad() || p_loads.requires_grad());
            at::AutoGradMode grad(true);
            const auto gc = p_gc.requires_grad() ? p_gc : p_gc.detach().set_requires_grad(true);
            auto force = assembly->assemble_force(gc, p_nodes, p_loads);
            return record ? force : force.detach();
        }

        /// Evaluates the strain or potential energy for the supplied state.
        ///
        /// @param[in] p_id Handle identifying a registered assembly snapshot.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_nodes Nodal coordinates in mesh order.
        /// @param[in] p_loads Load parameters in native assembly order.
        /// @return Strain or potential energy for the supplied state.
        Tensor energy(int64_t p_id, const Tensor &p_gc, const Tensor &p_nodes, const Tensor &p_loads)
        {
            const auto assembly = get_tensor_assembly(p_id);
            check_assembly_inputs(*assembly, p_gc, p_nodes, p_loads);
            const ReducedCoordinates coordinates(*assembly);
            const auto positions = (p_nodes + coordinates.displacement(p_gc, p_nodes)).to(assembly->m_device);
            auto total = p_gc.dot(coordinates.reference_load_residual(p_loads));
            for (const auto &term : energy_terms(*assembly, p_nodes.to(assembly->m_device)))
            {
                const auto &block = *term.m_block;
                const auto cell_energy =
                    block.evaluate(positions.index({block.m_nodes}), 0, false, false).m_energy.sum().to(p_gc.device());
                total =
                    total + (term.m_load_index < 0 ? cell_energy : p_loads[term.m_load_index] * cell_energy);
            }
            return total;
        }

        /// Expands a reduced vector into per-object fields.
        ///
        /// @param[in] p_id Handle identifying a registered assembly snapshot.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_nodes Nodal coordinates in mesh order.
        /// @return Reduced vector into per-object fields.
        std::vector<Tensor> redundant_coordinates(int64_t p_id, const Tensor &p_gc, const Tensor &p_nodes)
        {
            return ReducedCoordinates(*get_tensor_assembly(p_id)).redundant(p_gc, p_nodes);
        }

        /// Packs redundant fields into a reduced coordinate vector.
        ///
        /// @param[in] p_id Handle identifying a registered assembly snapshot.
        /// @param[in] p_fields Fields.
        /// @return Redundant fields into a reduced coordinate vector.
        Tensor reduced_coordinates(int64_t p_id, at::TensorList p_fields)
        {
            return ReducedCoordinates(*get_tensor_assembly(p_id)).reduced(p_fields);
        }

        using RegionData =
            std::tuple<Tensor, Tensor, Tensor, std::vector<std::string>, std::vector<std::string>,
                       std::vector<Tensor>, std::vector<int64_t>, std::vector<Tensor>>;
        /// Returns owned reference coordinates for binding an archived solid mesh.
        Tensor archived_nodes(int64_t p_id)
        {
            return points(get_tensor_assembly(p_id)->m_instance.m_part->m_nodes);
        }

        /// Enumerates named node sets and their mesh indices.
        ///
        /// @param[in] p_id Handle identifying a registered assembly snapshot.
        /// @return Named node sets and their mesh indices.
        std::tuple<std::vector<std::string>, std::vector<Tensor>> node_sets(int64_t p_id)
        {
            auto assembly = get_tensor_assembly(p_id);
            const auto &instance = assembly->m_instance;
            std::vector<std::string> names;
            std::vector<Tensor> rows;
            auto collect = [&](const std::string &name) {
                if (auto nodes = instance.node_set(name))
                {
                    names.push_back(name);
                    rows.push_back(at::tensor(nodes->get(), at::kLong));
                }
            };
            for (const auto &[name, _] : instance.m_part->m_node_sets)
                collect(name);
            for (const auto &[name, _] : instance.m_node_set_changes)
                if (!instance.m_part->m_node_sets.contains(name))
                    collect(name);
            return {names, rows};
        }

        /// Returns structural instance flags retained by a native archive.
        ///
        /// @param[in] p_id Handle identifying a registered assembly snapshot.
        /// @return Structural instance flags retained by a native archive.
        std::vector<std::string> disabled_instances(int64_t p_id)
        {
            const auto assembly = get_tensor_assembly(p_id);
            return {assembly->m_disabled_instances.begin(), assembly->m_disabled_instances.end()};
        }
        using PlacedTables =
            std::tuple<std::vector<std::string>, std::vector<int64_t>, std::vector<int64_t>,
                       std::vector<std::string>, std::vector<std::string>, std::vector<Tensor>>;
        /// Returns owned local table indices for a model constructed through the C ABI.
        ///
        /// @param[in] p_id Handle identifying a registered assembly snapshot.
        /// @return Owned local table indices for a model constructed through the C ABI.
        PlacedTables placed_tables(int64_t p_id)
        {
            const auto assembly = get_tensor_assembly(p_id);
            const auto &part = *assembly->m_instance.m_part;
            PlacedTables result;
            auto &[instances, sizes, owners, names, types, tables] = result;
            size_t offset = 0;
            for (const auto &instance : part.m_instance_order)
            {
                const auto prefix = part.table_name(instance, "");
                const auto append = [&](const std::string &p_name, const std::string &p_type,
                                        const auto &p_rows) {
                    owners.push_back(instances.size());
                    names.push_back(p_name.substr(prefix.size()));
                    types.push_back(p_type);
                    const auto width = p_type.empty() ? 1 : reference_cell(p_type).m_coefficients.size();
                    tables.push_back((at::tensor(p_rows, at::kLong) - static_cast<int64_t>(offset))
                                         .reshape({-1, static_cast<int64_t>(width)}));
                };
                for (const auto &[key, indices] : part.m_cells)
                    if (key.starts_with(prefix))
                        append(key, part.block_type(key), indices);
                for (const auto &[key, indices] : part.m_node_sets)
                    if (key.starts_with(prefix))
                        append(key, "", indices);
                for (const auto &[key, blocks] : part.m_surface_cells)
                    if (key.starts_with(prefix))
                        for (const auto &[width, indices] : blocks)
                            append(key, surface_name(width), indices);
                instances.push_back(instance);
                sizes.push_back(part.m_instance_sizes.at(instance));
                offset += sizes.back();
            }
            return result;
        }

        /// Looks up connectivity and material regions for an element type.
        ///
        /// @param[in] p_id Handle identifying a registered assembly snapshot.
        /// @param[in] p_type Type.
        /// @return Connectivity and material regions for an element type.
        RegionData element_data(int64_t p_id, const std::string &p_type)
        {
            const auto assembly = get_tensor_assembly(p_id);
            const auto &part = *assembly->m_instance.m_part;
            const auto width =
                static_cast<int64_t>(reference_cell(part.block_type(p_type)).m_coefficients.size());
            RegionData result;
            auto &[labels, cells, density, names, laws, rows, counts, parameters] = result;
            if (!part.m_cells.contains(p_type))
            {
                labels = at::empty({0}, at::kLong);
                cells = labels.reshape({0, width});
                density = at::empty({0}, at::kDouble);
                return result;
            }
            cells = at::tensor(part.m_cells.at(p_type), at::kLong).view({-1, width});
            labels = part.m_labels.contains(p_type) ? at::tensor(part.m_labels.at(p_type), at::kLong)
                                                    : at::arange(cells.size(0), at::kLong);
            density = part.m_densities.contains(p_type)
                          ? at::tensor(part.m_densities.at(p_type), at::kDouble)
                          : at::empty({0}, at::kDouble);
            const auto found = assembly->m_material_overrides.find(p_type);
            if (found == assembly->m_material_overrides.end() && !part.m_regions.contains(p_type))
                return result;
            const auto &regions =
                found == assembly->m_material_overrides.end() ? part.m_regions.at(p_type) : found->second;
            for (const auto &region : regions)
            {
                names.push_back(region.m_name);
                laws.push_back(region.m_law);
                rows.push_back(region.m_whole_block ? at::scalar_tensor(-1, at::kLong)
                                                    : at::tensor(region.m_rows, at::kLong));
                counts.push_back(region.m_parameters.size());
                for (const auto &parameter : region.m_parameters)
                    parameters.push_back(parameter.clone());
            }
            return result;
        }

        /// Registers an assembly snapshot with updated material regions.
        ///
        /// @param[in] p_id Handle identifying a registered assembly snapshot.
        /// @param[in] p_type Type.
        /// @param[in] p_names Names.
        /// @param[in] p_laws Constitutive law names in region order.
        /// @param[in] p_rows Rows assigned to each material region.
        /// @param[in] p_counts Number of parameters consumed by each material region.
        /// @param[in] p_parameters Parameters in the order required by the constitutive law.
        /// @return Handle to the registered snapshot with updated material regions.
        int64_t with_materials(int64_t p_id, const std::string &p_type, std::vector<std::string> p_names,
                               std::vector<std::string> p_laws, at::TensorList p_rows,
                               at::IntArrayRef p_counts, at::TensorList p_parameters)
        {
            Assembly assembly = *get_tensor_assembly(p_id);
            auto &regions = assembly.m_material_overrides[p_type];
            regions.clear();
            TORCH_CHECK(p_names.size() == p_laws.size() && p_rows.size() == p_names.size() &&
                            p_counts.size() == p_names.size(),
                        "Invalid material regions");
            size_t offset = 0;
            const auto &part = *assembly.m_instance.m_part;
            const auto n = part.m_cells.at(p_type).size() /
                           reference_cell(part.block_type(p_type)).m_coefficients.size();
            for (size_t i = 0; i < p_names.size(); ++i)
            {
                MaterialRegion region;
                region.m_name = p_names[i];
                region.m_law = p_laws[i];
                TORCH_CHECK(p_counts[i] == static_cast<int64_t>(material_parameter_count(region.m_law)) &&
                                offset + p_counts[i] <= p_parameters.size(),
                            "Invalid material parameter count");
                const auto rows = p_rows[i].cpu().to(at::kLong).contiguous();
                region.m_whole_block = rows.dim() == 0 && rows.item<int64_t>() == -1;
                if (!region.m_whole_block)
                {
                    TORCH_CHECK(rows.dim() == 1, "Invalid material region rows");
                    for (auto row : std::span(rows.const_data_ptr<int64_t>(), rows.numel()))
                    {
                        TORCH_CHECK(row >= 0 && static_cast<size_t>(row) < n,
                                    "Invalid material region index");
                        region.m_rows.push_back(row);
                    }
                }
                for (int64_t j = 0; j < p_counts[i]; ++j)
                    region.m_parameters.push_back(p_parameters[offset++].clone());
                regions.push_back(std::move(region));
            }
            TORCH_CHECK(offset == p_parameters.size(), "Unexpected material parameters");
            return share_tensor_assembly(assembly);
        }

        /// Advances the assembly using explicit time integration.
        ///
        /// @param[in] p_id Handle identifying a registered assembly snapshot.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_velocity Current generalized velocity vector.
        /// @param[in] p_inverse Whether to apply the inverse mapping.
        /// @param[in] p_step Integration step size.
        /// @param[in] p_end End time of integration.
        /// @param[in] p_storage Time interval for recording state histories.
        /// @param[in] p_next Next.
        /// @return Sample times and corresponding coordinate, velocity and acceleration histories.
        std::tuple<std::vector<Tensor>, std::vector<Tensor>, std::vector<Tensor>, std::vector<double>, double>
        integrate_explicit(int64_t p_id, const Tensor &p_gc, const Tensor &p_velocity,
                                          const Tensor &p_inverse, double p_step, double p_end,
                                          double p_storage, double p_next)
        {
            const DynamicExplicitSolver solver(p_step, p_end, p_storage);
            auto [history, next_storage] = solver.solve(*get_tensor_assembly(p_id), p_gc, p_velocity, p_inverse, p_next);
            return {std::move(history.m_coordinates), std::move(history.m_velocities),
                    std::move(history.m_accelerations), std::move(history.m_times), next_storage};
        }

        /// Advances the assembly using implicit time integration.
        ///
        /// @param[in] p_id Handle identifying a registered assembly snapshot.
        /// @param[in] gc Independent generalized coordinates.
        /// @param[in] v V.
        /// @param[in] i I.
        /// @param[in] m M.
        /// @param[in] dt Time increment.
        /// @param[in] end End time of integration.
        /// @param[in] beta Newmark displacement integration coefficient.
        /// @param[in] gamma Newmark velocity integration coefficient.
        /// @param[in] iterations Number or limit of nonlinear iterations for this solve.
        /// @param[in] tol Tol.
        /// @param[in] p_assembly_gc Generalized coordinates of the assembly.
        /// @return Sample times and corresponding coordinate, velocity and acceleration histories.
        std::tuple<std::vector<Tensor>, std::vector<Tensor>, std::vector<Tensor>, std::vector<double>>
        integrate_implicit(int64_t p_id, const Tensor &gc, const Tensor &v, const Tensor &i,
                                          const Tensor &m, double dt, double end, double beta, double gamma,
                                          int64_t iterations, double tol, const std::optional<Tensor> &p_assembly_gc)
        {
            const DynamicImplicitSolver solver(dt, end, beta, gamma, iterations, tol);
            auto history = solver.solve(*get_tensor_assembly(p_id), gc, v, i, m, p_assembly_gc);
            return {std::move(history.m_coordinates), std::move(history.m_velocities),
                    std::move(history.m_accelerations), std::move(history.m_times)};
        }

        /// Creates an initial field directly from the size of the active coordinate reduction.
        /// @param[in] p_id Registered assembly handle.
        /// @param[in] p_like Reference coordinates supplying dtype and device.
        /// @return Zero generalized coordinates.
        Tensor zero_coordinates(int64_t p_id, const Tensor &p_like)
        {
            return p_like.new_zeros({ReducedCoordinates(*get_tensor_assembly(p_id)).size()});
        }
        /// Maps coordinates between full and reduced representations.
        ///
        /// @param[in] p_id Handle identifying a registered assembly snapshot.
        /// @return Reduced index for each full component, with negative entries for eliminated components.
        Tensor coordinate_map(int64_t p_id)
        {
            return ReducedCoordinates(*get_tensor_assembly(p_id)).full_to_reduced();
        }

        /// Assembles the sparse mass in reduced coordinates.
        ///
        /// @param[in] p_id Handle identifying a registered assembly snapshot.
        /// @param[in] p_indices Zero-based indices into the corresponding data.
        /// @param[in] p_values Values corresponding to the entries in index order.
        /// @return Reduced mass indices and corresponding values.
        std::tuple<Tensor, Tensor> reduced_mass(int64_t p_id, const Tensor &p_indices, const Tensor &p_values)
        {
            const auto assembly = get_tensor_assembly(p_id);
            TORCH_CHECK(assembly->m_constraints.empty(),
                        "Constraint 'Couple' returned None from modify_mass_matrix().");
            const auto reduced = coordinate_map(p_id).index({p_indices});
            const auto active = (reduced >= 0).all(0);
            return {reduced.index({at::indexing::Slice(), active}), p_values.index({active})};
        }

        TORCH_LIBRARY(torchfea, m)
        {
            m.def("zero_coordinates",torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd,TORCH_FN(zero_coordinates)));
            m.def("reduced_mass",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(reduced_mass)));
            m.def("implicit_dynamics(int _0, Tensor _1, Tensor _2, Tensor _3, Tensor _4, float _5, "
                  "float _6, float _7, float _8, int _9, float _10, Tensor? assembly_gc=None) "
                  "-> (Tensor[], Tensor[], Tensor[], float[])",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(integrate_implicit)));
            m.def("critical_timestep", TORCH_FN(DynamicExplicitSolver::critical_timestep));
            m.def("explicit_dynamics",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(integrate_explicit)));
            m.def("inverse_lumped_mass", torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd,
                                                         TORCH_FN(DynamicExplicitSolver::inverse_lumped_mass)));
            m.def("node_sets",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(node_sets)));
            m.def("disabled_instances", torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(disabled_instances)));
            m.def("archived_nodes", TORCH_FN(archived_nodes));
            m.def("placed_tables", torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(placed_tables)));
            m.def("element_data",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(element_data)));
            m.def("with_materials",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(with_materials)));
            m.def("redundant_coordinates(int model, Tensor gc, Tensor nodes) -> Tensor[]",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd,
                                  TORCH_FN(redundant_coordinates)));
            m.def(
                "reduced_coordinates(int model, Tensor[] fields) -> Tensor",
                torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(reduced_coordinates)));
            m.def("potential_energy(int model, Tensor gc, Tensor nodes, Tensor loads) -> Tensor",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(energy)));
            m.def("assembly_field(int model, bool force, Tensor gc, Tensor nodes, Tensor loads) -> Tensor",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(assembly_field)));
        }
    } // namespace

    std::shared_ptr<const Assembly> get_tensor_assembly(int64_t p_id)
    {
        std::lock_guard lock(snapshot_mutex);
        const auto found = snapshots.find(p_id);
        TORCH_CHECK(found != snapshots.end(), "Expired TorchFEA assembly snapshot");
        return found->second;
    }

    void check_assembly_inputs(const Assembly &p_assembly, const Tensor &p_gc, const Tensor &p_nodes,
                               const Tensor &p_loads)
    {
        for (const auto &input : {p_gc, p_nodes, p_loads})
            TORCH_CHECK(input.device().is_cpu() && input.scalar_type() == at::kDouble,
                        "Expected CPU float64 model tensors");
        TORCH_CHECK(p_gc.dim() == 1 && p_nodes.dim() == 2 && p_nodes.size(1) == 3 &&
                        p_nodes.size(0) ==
                            static_cast<int64_t>(p_assembly.m_instance.m_part->m_nodes.size()) &&
                        p_loads.dim() == 1 &&
                        p_loads.numel() == static_cast<int64_t>(p_assembly.load_parameter_count()),
                    "Invalid TorchFEA model tensor dimensions");
    }

    int64_t share_tensor_assembly(const Assembly &p_assembly)
    {
        auto assembly = std::make_shared<Assembly>(p_assembly);
        assembly->freeze_load_parameters();
        std::lock_guard lock(snapshot_mutex);
        TORCH_CHECK(next_id < INT64_MAX, "TorchFEA assembly snapshot IDs exhausted");
        snapshots.emplace(++next_id, std::move(assembly));
        return next_id;
    }

    void apply_material_snapshot(Assembly &p_assembly, int64_t p_id)
    {
        const auto source = get_tensor_assembly(p_id);
        TORCH_CHECK(p_assembly.m_instance.m_part == source->m_instance.m_part,
                    "Material snapshot belongs to another model");
        p_assembly.m_material_overrides = source->m_material_overrides;
    }

    void release_tensor_assembly(int64_t p_id)
    {
        std::lock_guard lock(snapshot_mutex);
        snapshots.erase(p_id);
    }
} // namespace torchfea
