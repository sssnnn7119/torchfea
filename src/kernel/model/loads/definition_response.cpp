#include "model/loads/definition_response.h"
#include "model/definition_initialization.h"
#include "model/loads/pressure.h"
#include "utils/rotation.h"
#include <torch/library.h>

namespace torchfea
{

    void set_load_value(DefinitionFields &p_fields, const c10::IValue &p_value, bool p_pressure)
    {
        auto value = numeric_tensor(p_value, at::kDouble);
        if (p_fields.supports(DefinitionClass::BodyForce) || p_fields.supports(DefinitionClass::Moment) ||
            p_fields.supports(DefinitionClass::ConcentrateForce))
        {
            TORCH_CHECK_VALUE(value.numel() == 3, "Expected three load components");
            value = value.reshape({3});
        }
        p_fields.write(&LoadMembers::m_parameter_storage, p_pressure ? value.reshape({1}) : value);
    }

    void initialize_body_force(DefinitionFields &p_fields, const std::string &p_instance_name,
                               const std::string &p_element_name, const c10::IValue &p_force_density)
    {
        p_fields.write(&BodyForceMembers::m_instance_name, p_instance_name);
        p_fields.write(&BodyForceMembers::m_element_name, p_element_name);
        set_load_value(p_fields,
                       p_force_density.isNone() ? c10::IValue(at::tensor({0., 0., -9.81e-6}, at::kDouble))
                                                : p_force_density,
                       false);
    }

    void initialize_pressure(DefinitionFields &p_fields, const std::string &p_instance_name,
                             const std::string &p_surface_set, const c10::IValue &p_pressure)
    {
        p_fields.write(&SelectionMembers::m_instance_name, p_instance_name);
        p_fields.write(&LoadMembers::m_surface_set, p_surface_set);
        set_load_value(p_fields, p_pressure, true);
    }

    void initialize_concentrate_force(DefinitionFields &p_fields, const std::string &p_rp_name,
                                      const c10::IValue &p_force)
    {
        p_fields.write(&SelectionMembers::m_rp_name, p_rp_name);
        p_fields.write(&LoadMembers::m_rp_index, {});
        set_load_value(p_fields, p_force, false);
    }

    void initialize_moment(DefinitionFields &p_fields, const std::string &p_rp_name,
                           const c10::IValue &p_moment)
    {
        p_fields.write(&SelectionMembers::m_rp_name, p_rp_name);
        p_fields.write(&LoadMembers::m_rp_index, {});
        set_load_value(p_fields, p_moment, false);
    }

    /// Binds a load to its reference block or instance and builds its reusable indices.
    void initialize_load(const c10::intrusive_ptr<DefinitionFields> &p_load, const Assembly &p_assembly)
    {
        if (p_load->supports(DefinitionClass::Moment) ||
            p_load->supports(DefinitionClass::ConcentrateForce))
        {
            const auto rp = p_assembly.registry("rp")->get(
                p_load->read(&SelectionMembers::m_rp_name).toStringRef());
            const auto index = rp->read(&ObjectMembers::m_rgc_index).toInt();
            const auto start =
                p_assembly.offsets().at(index) + (p_load->supports(DefinitionClass::Moment) ? 3 : 0);
            p_load->write(&LoadMembers::m_rp_index, index);
            p_load->write(&AssemblyIndicesMembers::m_indices_force,
                          at::arange(start, start + 3, at::kLong));
            return;
        }
        const bool pressure = p_load->supports(DefinitionClass::Pressure);
        const auto instance =
            p_assembly.registry("instance")->get((pressure ? p_load->read(&SelectionMembers::m_instance_name)
                                                   : p_load->read(&BodyForceMembers::m_instance_name))
                                             .toStringRef());
        const auto part =
            p_assembly.registry("part")->get(instance->read(&InstanceMembers::m_part_name).toStringRef());
        if (pressure)
            p_load->write(&LoadMembers::m_load_index, instance->read(&ObjectMembers::m_rgc_index));
        else
            p_load->write(&SelectionMembers::m_instance_rgc_index,
                          instance->read(&ObjectMembers::m_rgc_index));
        if (!pressure)
        {
            const auto block = part->read(&PartMembers::m_elems)
                                   .toCustomClass<DefinitionRegistry>()
                                   ->get(p_load->read(&BodyForceMembers::m_element_name).toStringRef());
            p_load->write(&BodyForceMembers::m_element, block);
            p_load->write(&BodyForceMembers::m_pd_u_indices,
                          cartesian_dofs(block->read(&ElementMembers::m_connectivity).toTensor(),
                                         instance->read(&ObjectMembers::m_index_start).toInt()));
            p_load->write(
                &BodyForceMembers::m_pd_u_values,
                body_nodal_forces(p_load->read(&LoadMembers::m_parameter_storage).toTensor(),
                                  block->read(&ElementMembers::m_gaussian_weight).toTensor(),
                                  block->read(&ElementMembers::m_shape_function_d0_gaussian).toTensor())
                    .flatten());
        }
    }

    namespace
    {
        using Fields = c10::intrusive_ptr<DefinitionFields>;
        using Definition = c10::intrusive_ptr<Assembly>;

        /// Computes the signed work of a force or moment in reference-point coordinates.
        /// @param[in] p_coordinates Reference-point translation followed by rotation.
        /// @param[in] p_components Three components in global axes.
        /// @param[in] p_moment Selects the rotational components for an applied moment.
        /// @return Scalar potential in the editable load convention.
        Tensor reference_work(const Tensor &p_coordinates, const Tensor &p_components, bool p_moment)
        {
            return (p_coordinates.narrow(0, p_moment ? 3 : 0, 3) * p_components).sum();
        }
        /// Scales a scalar load potential or the value fields of an indexed force and optional tangent.
        /// @param[in] p_fields Potential alone or alternating indices and values.
        /// @param[in] p_load Load definition storing the current scalar continuation factor.
        /// @return Scaled fields in the original order.
        std::vector<Tensor> scale_load(at::TensorList p_fields, const c10::intrusive_ptr<DefinitionFields> &p_load)
        {
            auto result = p_fields.vec();
            TORCH_CHECK_VALUE(result.size() == 1 || result.size() == 2 || result.size() == 4,
                              "Invalid load fields");
            const size_t first = result.size() == 1 ? 0 : 1;
            const auto value = p_load->read(&LoadMembers::m_continuation_factor);
            const auto factor = value.isTensor() ? value.toTensor().to(result[first])
                                                  : at::scalar_tensor(value.toScalar(), result[first].options());
            for (size_t i = first; i < result.size(); i += 2)
                result[i] = result[i] * factor;
            return result;
        }

        /// Evaluates the public load energy, force or tangent using the native definition and current
        /// coordinates.
        std::vector<Tensor> load_response(const Fields &p_load, const Definition &p_assembly,
                                          const std::vector<Tensor> &p_fields, int64_t p_order)
        {
            const auto parameters = p_load->read(&LoadMembers::m_parameter_storage).toTensor();
            const bool body = p_load->supports(DefinitionClass::BodyForce);
            const bool pressure = p_load->supports(DefinitionClass::Pressure);
            if (pressure || (body && !p_order))
            {
                const auto instance =
                    p_assembly->registry("instance")->get((pressure ? p_load->read(&SelectionMembers::m_instance_name)
                                                           : p_load->read(&BodyForceMembers::m_instance_name))
                                                     .toStringRef());
                const auto part =
                    p_assembly->registry("part")->get(instance->read(&InstanceMembers::m_part_name).toStringRef());
                const auto reference =
                    placed_nodes(part->read(&PartMembers::m_nodes).toTensor(),
                                 instance->read(&InstanceMembers::m_rotation).toOptional<Tensor>(),
                                 instance->read(&InstanceMembers::m_translation).toOptional<Tensor>());
                const auto nodes =
                    reference + p_fields.at(instance->read(&ObjectMembers::m_rgc_index).toInt());
                if (pressure)
                    return Pressure::surface_response(
                        nodes, part->named_surface(p_load->read(&LoadMembers::m_surface_set).toStringRef()),
                        parameters.reshape({}), instance->read(&ObjectMembers::m_index_start).toInt(),
                        p_order);
                const auto block = part->read(&PartMembers::m_elems)
                                       .toCustomClass<DefinitionRegistry>()
                                       ->get(p_load->read(&BodyForceMembers::m_element_name).toStringRef());
                return {body_energy(nodes, block->read(&ElementMembers::m_connectivity).toTensor(),
                                    parameters, block->read(&ElementMembers::m_gaussian_weight).toTensor(),
                                    block->read(&ElementMembers::m_shape_function_d0_gaussian).toTensor())};
            }
            if (!p_order)
                return {reference_work(p_fields.at(p_load->read(&LoadMembers::m_rp_index).toInt()),
                                       parameters, p_load->supports(DefinitionClass::Moment))};
            std::vector<Tensor> response{(body ? p_load->read(&BodyForceMembers::m_pd_u_indices)
                                               : p_load->read(&AssemblyIndicesMembers::m_indices_force))
                                             .toTensor()
                                             .flatten(),
                                         body ? p_load->read(&BodyForceMembers::m_pd_u_values).toTensor()
                                              : parameters};
            if (p_order == 2)
            {
                response.push_back(
                    at::zeros({2, 0}, parameters.options().dtype(body ? at::kLong : at::kInt)));
                response.push_back(at::zeros({0}, at::TensorOptions().device(parameters.device())));
            }
            return response;
        }
        TORCH_LIBRARY_FRAGMENT(torchfea, m)
        {
            m.def("load_definition_response", TORCH_FN(load_response));
            m.def("scale_load",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(scale_load)));
        }
    } // namespace
} // namespace torchfea
