#include "bindings/c_api.h"
#include "model/assembly.h"
#include "bindings/definition_initialization.h"
#include "bindings/tensor_assembly.h"
#include "bindings/coordinate_fields.h"
#include "solver/definition_initialization.h"
#include "model/elements/dimension3/C3base.h"
#include "model/elements/material_region.h"
#include <ATen/DLConvertor.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/function.h>
#include <torch/custom_class.h>
#include <deque>
#include <limits>
#include <string_view>

namespace
{
    using Value = c10::IValue;
    using Type = c10::TypePtr;
    using Stack = std::vector<Value>;

    /// Converts a tagged host value into a native value using the declared method signature.
    Value unpack(const torchfea_value &p_value, Type p_type = c10::AnyType::get())
    {
        if (auto optional = p_type->cast<c10::OptionalType>())
            p_type = optional->getElementType();
        const auto *children = static_cast<const torchfea_value *>(p_value.m_data);
        TORCH_CHECK_VALUE(p_value.m_data || !p_value.m_count, "Null span in C API argument");
        switch (p_value.m_kind)
        {
        case TORCHFEA_NONE:
            return {};
        case TORCHFEA_BOOL:
            return static_cast<bool>(p_value.m_integer);
        case TORCHFEA_INTEGER:
            if (p_type == c10::FloatType::get())
                return static_cast<double>(p_value.m_integer);
            return p_value.m_integer;
        case TORCHFEA_REAL:
            return p_value.m_real;
        case TORCHFEA_STRING: {
            std::string text(p_value.m_data ? static_cast<const char *>(p_value.m_data) : "", p_value.m_count);
            if (p_type == c10::DeviceObjType::get())
                return c10::Device(text);
            return text;
        }
        case TORCHFEA_TENSOR:
            TORCH_CHECK_VALUE(p_value.m_data, "Null tensor");
            return *static_cast<const at::Tensor *>(p_value.m_data);
        case TORCHFEA_OBJECT:
            TORCH_CHECK_VALUE(p_value.m_data, "Null native object");
            return *static_cast<const Value *>(p_value.m_data);
        case TORCHFEA_TUPLE:
        case TORCHFEA_LIST: {
            const auto list = p_type->cast<c10::ListType>();
            const auto tuple = p_type->cast<c10::TupleType>();
            TORCH_CHECK_VALUE(!tuple || tuple->elements().size() == p_value.m_count, "Invalid tuple length");
            Stack entries;
            for (size_t i = 0; i < p_value.m_count; ++i)
                entries.push_back(unpack(children[i], list    ? list->getElementType()
                                                      : tuple ? tuple->elements()[i]
                                                              : c10::AnyType::get()));
            if (tuple || (!list && p_value.m_kind == TORCHFEA_TUPLE))
                return c10::ivalue::Tuple::create(std::move(entries));
            Type element = list ? list->getElementType() : c10::AnyType::get();
            if (!list && !entries.empty())
            {
                element = entries.front().type();
                for (const auto &v : entries)
                    if (!v.type()->isSubtypeOf(*element))
                    {
                        element = c10::AnyType::get();
                        break;
                    }
            }
            c10::List<Value> result(element);
            for (auto &entry : entries)
                result.push_back(std::move(entry));
            return result;
        }
        case TORCHFEA_DICT: {
            TORCH_CHECK_VALUE(p_value.m_count <= std::numeric_limits<size_t>::max() / 2,
                              "Dictionary too large");
            const auto dict = p_type->cast<c10::DictType>();
            c10::Dict<Value, Value> result(dict ? dict->getKeyType() : c10::StringType::get(),
                                           dict ? dict->getValueType() : c10::AnyType::get());
            for (size_t i = 0; i < p_value.m_count; ++i)
                result.insert(unpack(children[2 * i], result.keyType()),
                              unpack(children[2 * i + 1], result.valueType()));
            return result;
        }
        default:
            TORCH_CHECK_VALUE(false, "Unknown C API value tag ", p_value.m_kind);
        }
    }

    /// Preserves host callback context across nested calls on the same thread.
    thread_local const torchfea_call *active_call = nullptr;
    struct CallScope
    {
        const torchfea_call *m_previous;
        explicit CallScope(const torchfea_call *p_call) : m_previous(active_call)
        {
            active_call = p_call;
        }
        ~CallScope()
        {
            active_call = this->m_previous;
        }
    };

    /// Translates all native exceptions into the calling thread's C ABI status and error text.
    template <class F> torchfea_status protect(F p_fn)
    {
        try
        {
            p_fn();
            return TORCHFEA_OK;
        }
        catch (const c10::IndexError &e)
        {
            return torchfea::set_api_error(e.what_without_backtrace(), TORCHFEA_INDEX_ERROR);
        }
        catch (const std::out_of_range &e)
        {
            return torchfea::set_api_error(e.what(), TORCHFEA_INDEX_ERROR);
        }
        catch (const c10::ValueError &e)
        {
            return torchfea::set_api_error(e.what_without_backtrace(), TORCHFEA_INVALID_ARGUMENT);
        }
        catch (const std::invalid_argument &e)
        {
            return torchfea::set_api_error(e.what(), TORCHFEA_INVALID_ARGUMENT);
        }
        catch (const c10::Error &e)
        {
            return torchfea::set_api_error(e.what_without_backtrace(), TORCHFEA_FAILURE);
        }
        catch (const std::exception &e)
        {
            return torchfea::set_api_error(e.what(), TORCHFEA_FAILURE);
        }
        catch (...)
        {
            return torchfea::set_api_error("Unknown C API exception", TORCHFEA_FAILURE);
        }
    }

    /// Binds positional arguments and applies defaults from the native schema.
    Stack arguments(const torchfea_call &p_call, const c10::FunctionSchema &p_schema,
                    const Value *p_receiver = nullptr)
    {
        Stack stack;
        if (p_receiver)
            stack.push_back(*p_receiver);
        const auto &params = p_schema.arguments();
        const size_t offset = stack.size();
        TORCH_CHECK_VALUE(offset <= params.size() && p_call.m_count <= params.size() - offset,
                          "Too many arguments for ", p_schema.name());
        for (size_t i = 0; i < p_call.m_count; ++i)
            stack.push_back(unpack(p_call.m_arguments[i], params[i + offset].type()));
        while (stack.size() < params.size())
        {
            const auto &param = params[stack.size()];
            TORCH_CHECK_VALUE(param.default_value(), "Missing argument ", param.name());
            stack.push_back(*param.default_value());
        }
        return stack;
    }
    /// Packs the method's zero, one or multiple return values into one ABI result.
    Value returned(Stack p_stack)
    {
        if (p_stack.empty())
            return {};
        if (p_stack.size() == 1)
            return std::move(p_stack[0]);
        return c10::ivalue::Tuple::create(std::move(p_stack));
    }
}

/// Owns the native objects, tensors and spans borrowed from a returned value tree.
struct torchfea_value_result
{
    Value m_source;
    std::deque<Value> m_leaves;
    std::deque<std::vector<torchfea_value>> m_blocks;
    torchfea_value m_root;

    explicit torchfea_value_result(Value p_value) : m_source(std::move(p_value)), m_root(this->pack(this->m_source))
    {
    }
    /// Builds a borrowed view backed by this result's stable tensor, string and container storage.
    torchfea_value pack(const Value &p_v)
    {
        torchfea_value result{};
        if (p_v.isNone())
            return result;
        if (p_v.isBool())
        {
            result.m_kind = TORCHFEA_BOOL;
            result.m_integer = p_v.toBool();
        }
        else if (p_v.isInt())
        {
            result.m_kind = TORCHFEA_INTEGER;
            result.m_integer = p_v.toInt();
        }
        else if (p_v.isDouble())
        {
            result.m_kind = TORCHFEA_REAL;
            result.m_real = p_v.toDouble();
        }
        else if (p_v.isString())
        {
            result.m_kind = TORCHFEA_STRING;
            auto &s = p_v.toStringRef();
            result.m_data = s.data();
            result.m_count = s.size();
        }
        else if (p_v.isTensor())
        {
            result.m_kind = TORCHFEA_TENSOR;
            result.m_data = &this->m_leaves.emplace_back(p_v).toTensor();
        }
        else if (p_v.isObject())
        {
            result.m_kind = TORCHFEA_OBJECT;
            result.m_data = &this->m_leaves.emplace_back(p_v);
        }
        else
        {
            auto &items = this->m_blocks.emplace_back();
            if (p_v.isTuple())
            {
                result.m_kind = TORCHFEA_TUPLE;
                for (const auto &item : p_v.toTupleRef().elements())
                    items.push_back(this->pack(item));
            }
            else if (p_v.isList())
            {
                result.m_kind = TORCHFEA_LIST;
                for (const auto &item : p_v.toListRef())
                    items.push_back(this->pack(item));
            }
            else if (p_v.isGenericDict())
            {
                result.m_kind = TORCHFEA_DICT;
                for (const auto &entry : p_v.toGenericDict())
                {
                    items.push_back(this->pack(entry.key()));
                    items.push_back(this->pack(entry.value()));
                }
            }
            else
                TORCH_CHECK_VALUE(false, "Unsupported C API result ", p_v.tagKind());
            result.m_data = items.data();
            result.m_count = items.size() / (p_v.isGenericDict() ? 2 : 1);
        }
        return result;
    }
};

const torchfea_value *torchfea_value_view(const torchfea_value_result *p_r)
{
    return p_r ? &p_r->m_root : nullptr;
}
void torchfea_value_free(torchfea_value_result *p_r)
{
    delete p_r;
}
void *torchfea_tensor_retain(const void *p_t)
{
    return p_t ? new (std::nothrow) at::Tensor(*static_cast<const at::Tensor *>(p_t)) : nullptr;
}
void torchfea_tensor_free(void *p_t)
{
    delete static_cast<at::Tensor *>(p_t);
}
void *torchfea_object_retain(const void *p_o)
{
    return p_o ? new (std::nothrow) Value(*static_cast<const Value *>(p_o)) : nullptr;
}
void torchfea_object_free(void *p_o)
{
    delete static_cast<Value *>(p_o);
}
const char *torchfea_object_type(const void *p_o)
{
    return p_o ? static_cast<const Value *>(p_o)->toObjectRef().type()->name()->name().c_str() : nullptr;
}
torchfea_status torchfea_tensor_from_dlpack(void *p_p, void **p_out)
{
    return protect([&] {
        TORCH_CHECK_VALUE(p_p && p_out, "Missing DLPack input");
        *p_out = nullptr;
        auto t = std::make_unique<at::Tensor>();
        *t = at::fromDLPack(static_cast<DLManagedTensor *>(p_p));
        *p_out = t.release();
    });
}
torchfea_status torchfea_tensor_to_dlpack(const void *p_p, void **p_out)
{
    return protect([&] {
        TORCH_CHECK_VALUE(p_p && p_out, "Missing DLPack output");
        *p_out = nullptr;
        *p_out = at::toDLPack(*static_cast<const at::Tensor *>(p_p));
    });
}
torchfea_status torchfea_value_copy(const torchfea_value *p_p, torchfea_value_result **p_out)
{
    return protect([&] {
        TORCH_CHECK_VALUE(p_p && p_out, "Missing value");
        *p_out = nullptr;
        *p_out = new torchfea_value_result(unpack(*p_p));
    });
}
c10::IValue torchfea::host_callback(int p_operation, const Value &p_v)
{
    TORCH_CHECK(active_call && active_call->m_callback, "A synchronous host callback is required");
    torchfea_value_result input(p_v);
    torchfea_value_result *raw = nullptr;
    const auto ok = active_call->m_callback(active_call->m_context, p_operation, &input.m_root, &raw);
    std::unique_ptr<torchfea_value_result> output(raw);
    TORCH_CHECK(ok && output, "Host callback failed");
    return output->m_source;
}

namespace
{
    /// Validates a C call and transfers ownership of its result to the caller.
    template <class F> torchfea_status invoke(const torchfea_call *p_call, torchfea_value_result **p_out, F p_fn)
    {
        return protect([&] {
            TORCH_CHECK_VALUE(p_out, "Missing output");
            *p_out = nullptr;
            TORCH_CHECK_VALUE(p_call && (!p_call->m_count || p_call->m_arguments), "Missing arguments");
            CallScope scope(p_call);
            *p_out = new torchfea_value_result(p_fn(*p_call));
        });
    }
    /// Invokes a method on a checked editable object or creates an instance for a constructor call.
    Value method(const torchfea_call &p_call, const char *p_cls, const char *p_name)
    {
        const auto type = torch::getCustomClass(std::string("__torch__.torch.classes.torchfea.") + p_cls);
        TORCH_CHECK(type, "Unavailable native class ", p_cls);
        auto &function = type->getMethod(p_name);
        const bool create = std::string_view(p_name) == "__init__";
        Value receiver;
        if (create)
            receiver = c10::ivalue::Object::create(type, 1);
        else
        {
            TORCH_CHECK_VALUE(p_call.m_count && p_call.m_arguments[0].m_kind == TORCHFEA_OBJECT,
                              "Missing native receiver");
            receiver = unpack(p_call.m_arguments[0]);
            TORCH_CHECK_VALUE(receiver.type() == type, "Incorrect receiver for ", p_cls);
        }
        auto stack = arguments(p_call, function.getSchema(), create ? &receiver : nullptr);
        function.run(stack);
        return create ? receiver : returned(std::move(stack));
    }
}

#define TORCHFEA_OPERATOR(symbol, name, overload)                                                            \
    torchfea_status torchfea_##symbol(const torchfea_call *call, torchfea_value_result **out)                \
    {                                                                                                        \
        return invoke(call, out, [&](const torchfea_call &args) {                                            \
            static const auto op =                                                                           \
                c10::Dispatcher::singleton().findSchemaOrThrow("torchfea::" name, overload);                 \
            auto stack = arguments(args, op.schema());                                                       \
            op.callBoxed(&stack);                                                                            \
            return returned(std::move(stack));                                                               \
        });                                                                                                  \
    }
#define TORCHFEA_METHOD(symbol, cls, name)                                                                   \
    torchfea_status torchfea_##symbol(const torchfea_call *call, torchfea_value_result **out)                \
    {                                                                                                        \
        return invoke(call, out, [&](const torchfea_call &args) { return method(args, cls, name); });        \
    }
#include "c_api_methods.inc"
#undef TORCHFEA_METHOD
#undef TORCHFEA_OPERATOR

namespace
{
    /// Checks the receiver and arity before dereferencing any C call arguments.
    template <class Owner> c10::intrusive_ptr<Owner> receiver(const torchfea_call &p_call, size_t p_count)
    {
        TORCH_CHECK_VALUE(p_call.m_count == p_count && p_call.m_arguments[0].m_kind == TORCHFEA_OBJECT,
                          "Incorrect receiver or argument count");
        return unpack(p_call.m_arguments[0]).toCustomClass<Owner>();
    }

    /// Validates both the opaque handle type and the concrete model class.
    template <torchfea::DefinitionClass Owner>
    c10::intrusive_ptr<torchfea::DefinitionFields> definition(const torchfea_call &p_call, size_t p_count)
    {
        auto object = receiver<torchfea::DefinitionFields>(p_call, p_count);
        TORCH_CHECK_VALUE(object->supports(Owner), "Incorrect definition class: ", object->m_type);
        return object;
    }

    /// Reads a statically selected native model member.
    template <torchfea::DefinitionClass Owner, auto Member>
    torchfea_status read_member(const torchfea_call *p_call, torchfea_value_result **p_out)
    {
        return invoke(p_call, p_out,
                      [](const torchfea_call &p_args) { return definition<Owner>(p_args, 1)->read(Member); });
    }

    /// Writes a statically selected member and preserves integer-list types for empty selections.
    template <torchfea::DefinitionClass Owner, auto Member>
    torchfea_status write_member(const torchfea_call *p_call, torchfea_value_result **p_out)
    {
        return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
            const auto owner = definition<Owner>(p_args, 2);
            const auto &value = p_args.m_arguments[1];
            if (value.m_kind == TORCHFEA_LIST && value.m_count == 0)
            {
                owner->write(Member, std::vector<int64_t>{});
                return {};
            }
            auto replacement = unpack(value);
            if constexpr (std::is_same_v<decltype(Member), decltype(&torchfea::InstanceMembers::m_part)> ||
                          std::is_same_v<decltype(Member), decltype(&torchfea::PartMembers::m_surfaces)>)
            {
                constexpr auto expected =
                    Owner == torchfea::DefinitionClass::Instance ? torchfea::DefinitionClass::Part
                                                                  : torchfea::DefinitionClass::Surfaces;
                TORCH_CHECK_VALUE(
                    replacement.isNone() ||
                        (replacement.isObject() &&
                         replacement.toCustomClass<torchfea::DefinitionFields>()->supports(expected)),
                    "Incorrect child definition class");
            }
            owner->write(Member, std::move(replacement));
            return {};
        });
    }
}

#define TORCHFEA_MEMBER_SELECTOR(cls, getter, setter, member)                                                \
    torchfea_status torchfea_##getter(const torchfea_call *p_call, torchfea_value_result **p_out)            \
    {                                                                                                        \
        return read_member<torchfea::DefinitionClass::cls, member>(p_call, p_out);                            \
    }                                                                                                        \
    torchfea_status torchfea_##setter(const torchfea_call *p_call, torchfea_value_result **p_out)            \
    {                                                                                                        \
        return write_member<torchfea::DefinitionClass::cls, member>(p_call, p_out);                           \
    }
#define TORCHFEA_MEMBER(cls, getter, setter, member) \
    TORCHFEA_MEMBER_SELECTOR(cls, getter, setter, &torchfea::member)
TORCHFEA_MEMBER(ArrudaBoyce, arruda_boyce_get_mu, arruda_boyce_set_mu, MaterialMembers::m_mu)
TORCHFEA_MEMBER(ArrudaBoyce, arruda_boyce_get_n, arruda_boyce_set_n, MaterialMembers::m_n)
TORCHFEA_MEMBER(ArrudaBoyce, arruda_boyce_get_kappa, arruda_boyce_set_kappa, MaterialMembers::m_kappa)
TORCHFEA_MEMBER(BaseElement, base_element_get_elems, base_element_set_elems, ElementMembers::m_connectivity)
TORCHFEA_MEMBER(BaseElement, base_element_get_elems_index, base_element_set_elems_index,
                ElementMembers::m_elems_index)
TORCHFEA_MEMBER(BaseElement, base_element_get_density, base_element_set_density, ElementMembers::m_density)
TORCHFEA_MEMBER(BaseElement, base_element_get_gaussian_weight, base_element_set_gaussian_weight,
                ElementMembers::m_gaussian_weight)
TORCHFEA_MEMBER(BaseElement, base_element_get_indices_force, base_element_set_indices_force,
                AssemblyIndicesMembers::m_indices_force)
TORCHFEA_MEMBER(BaseElement, base_element_get_indices_matrix, base_element_set_indices_matrix,
                AssemblyIndicesMembers::m_indices_matrix)
TORCHFEA_MEMBER(BaseElement, base_element_get_index_matrix_coalesce, base_element_set_index_matrix_coalesce,
                AssemblyIndicesMembers::m_index_matrix_coalesce)
TORCHFEA_MEMBER(BaseElement, base_element_get_materials, base_element_set_materials,
                ElementMembers::m_materials)
TORCHFEA_MEMBER(BaseLoad, base_load_get_parameter_storage, base_load_set_parameter_storage,
                LoadMembers::m_parameter_storage)
TORCHFEA_MEMBER_SELECTOR(BaseObj, base_obj_get_enabled, base_obj_set_enabled, torchfea::ObjectMembers::m_enabled)
TORCHFEA_MEMBER_SELECTOR(BaseObj, base_obj_get_index_start, base_obj_set_index_start,
                         torchfea::ObjectMembers::m_index_start)
TORCHFEA_MEMBER_SELECTOR(BaseObj, base_obj_get_rgc_requirements, base_obj_set_rgc_requirements,
                         torchfea::ObjectMembers::m_RGC_requirements)
TORCHFEA_MEMBER_SELECTOR(BaseObj, base_obj_get_rgc_index, base_obj_set_rgc_index, torchfea::ObjectMembers::m_RGC_index)
TORCHFEA_MEMBER(BodyForce, body_force_get_instance_name, body_force_set_instance_name,
                BodyForceMembers::m_instance_name)
TORCHFEA_MEMBER(BodyForce, body_force_get_element_name, body_force_set_element_name,
                BodyForceMembers::m_element_name)
TORCHFEA_MEMBER(BoundaryCondition, boundary_condition_get_instance_name, boundary_condition_set_instance_name,
                SelectionMembers::m_instance_name)
TORCHFEA_MEMBER(BoundaryCondition, boundary_condition_get_index_do_f, boundary_condition_set_index_do_f,
                BoundaryMembers::m_dof_indices)
TORCHFEA_MEMBER(BoundaryCondition, boundary_condition_get_set_nodes_name,
                boundary_condition_set_set_nodes_name, SelectionMembers::m_set_nodes_name)
TORCHFEA_MEMBER(BoundaryCondition, boundary_condition_get_constraint_index,
                boundary_condition_set_constraint_index, BoundaryMembers::m_constraint_index)
TORCHFEA_MEMBER(BoundaryCondition, boundary_condition_get_index_nodes, boundary_condition_set_index_nodes,
                BoundaryMembers::m_index_nodes)
TORCHFEA_MEMBER(BoundaryConditionRP, boundary_condition_rp_get_rp_name, boundary_condition_rp_set_rp_name,
                SelectionMembers::m_rp_name)
TORCHFEA_MEMBER(BoundaryConditionRP, boundary_condition_rp_get_index_do_f,
                boundary_condition_rp_set_index_do_f, BoundaryMembers::m_dof_indices)
TORCHFEA_MEMBER(BoundaryConditionRP, boundary_condition_rp_get_constraint_index,
                boundary_condition_rp_set_constraint_index, BoundaryMembers::m_constraint_index)
TORCHFEA_MEMBER(ConcentrateForce, concentrate_force_get_rp_name, concentrate_force_set_rp_name,
                SelectionMembers::m_rp_name)
torchfea_status torchfea_continuous_load_get_continuation_factor(const torchfea_call *p_call,
                                                                 torchfea_value_result **p_out)
{
    return read_member<torchfea::DefinitionClass::ContinuousLoad,
                       &torchfea::LoadMembers::m_continuation_factor>(p_call, p_out);
}
torchfea_status torchfea_continuous_load_set_continuation_factor(const torchfea_call *p_call,
                                                                 torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto object = definition<torchfea::DefinitionClass::ContinuousLoad>(p_args, 2);
        const auto value = unpack(p_args.m_arguments[1]);
        TORCH_CHECK_VALUE(!value.isTensor() || value.toTensor().numel() == 1,
                          "continuation_factor must be a scalar");
        object->write(&torchfea::LoadMembers::m_continuation_factor,
                      value.isScalar() ? Value(value.toScalar().toDouble()) : value);
        return {};
    });
}
TORCHFEA_MEMBER(Couple, couple_get_rp_name, couple_set_rp_name, SelectionMembers::m_rp_name)
TORCHFEA_MEMBER(Couple, couple_get_instance_name, couple_set_instance_name, SelectionMembers::m_instance_name)
TORCHFEA_MEMBER(Couple, couple_get_set_nodes_name, couple_set_set_nodes_name,
                SelectionMembers::m_set_nodes_name)
TORCHFEA_MEMBER(Couple, couple_get_couple_index, couple_set_couple_index, CoupleMembers::m_couple_index)
TORCHFEA_MEMBER(Couple, couple_get_rp_index, couple_set_rp_index, CoupleMembers::m_reference_index)
TORCHFEA_MEMBER(Couple, couple_get_index_nodes, couple_set_index_nodes, CoupleMembers::m_node_indices)
TORCHFEA_MEMBER(Couple, couple_get_instance_rgc_index, couple_set_instance_rgc_index,
                SelectionMembers::m_instance_rgc_index)
TORCHFEA_MEMBER(Couple, couple_get_node_lookup, couple_set_node_lookup, CoupleMembers::m_node_lookup)
TORCHFEA_MEMBER(Couple, couple_get_ref_location, couple_set_ref_location, CoupleMembers::m_ref_location)
TORCHFEA_MEMBER(Element3D, element_3_d_get_d_nw, element_3_d_set_d_nw, ElementMembers::m_d_nw)
TORCHFEA_MEMBER(Element3D, element_3_d_get_shape_function_d0_gaussian,
                element_3_d_set_shape_function_d0_gaussian, ElementMembers::m_shape_function_d0_gaussian)
TORCHFEA_MEMBER(Element3D, element_3_d_get_shape_function_d1_gaussian,
                element_3_d_set_shape_function_d1_gaussian, ElementMembers::m_shape_function_d1_gaussian)
TORCHFEA_MEMBER(Element3D, element_3_d_get_shape_function_d2_gaussian,
                element_3_d_set_shape_function_d2_gaussian, ElementMembers::m_shape_function_d2_gaussian)
TORCHFEA_MEMBER(Gent, gent_get_mu, gent_set_mu, MaterialMembers::m_mu)
TORCHFEA_MEMBER(Gent, gent_get_jm, gent_set_jm, MaterialMembers::m_jm)
TORCHFEA_MEMBER(Gent, gent_get_kappa, gent_set_kappa, MaterialMembers::m_kappa)
TORCHFEA_MEMBER(Instance, instance_get_part_name, instance_set_part_name, InstanceMembers::m_part_name)
TORCHFEA_MEMBER(Instance, instance_get_translation, instance_set_translation, InstanceMembers::m_translation)
TORCHFEA_MEMBER(Instance, instance_get_rotation, instance_set_rotation, InstanceMembers::m_rotation)
TORCHFEA_MEMBER(Instance, instance_get_rotation_matrix, instance_set_rotation_matrix,
                InstanceMembers::m_rotation_matrix)
TORCHFEA_MEMBER(Instance, instance_get_part, instance_set_part, InstanceMembers::m_part)
TORCHFEA_MEMBER(LinearElastic, linear_elastic_get_e, linear_elastic_set_e, MaterialMembers::m_e)
TORCHFEA_MEMBER(LinearElastic, linear_elastic_get_nu, linear_elastic_set_nu, MaterialMembers::m_nu)
TORCHFEA_MEMBER(LinearElastic, linear_elastic_get_lambda, linear_elastic_set_lambda,
                MaterialMembers::m_lambda)
TORCHFEA_MEMBER(LinearElastic, linear_elastic_get_mu, linear_elastic_set_mu, MaterialMembers::m_mu)
TORCHFEA_MEMBER(MaterialsBase, materials_base_get_type, materials_base_set_type, MaterialMembers::m_type)
TORCHFEA_MEMBER(Moment, moment_get_rp_name, moment_set_rp_name, SelectionMembers::m_rp_name)
TORCHFEA_MEMBER(MooneyRivlin, mooney_rivlin_get_c10, mooney_rivlin_set_c10, MaterialMembers::m_c10)
TORCHFEA_MEMBER(MooneyRivlin, mooney_rivlin_get_c01, mooney_rivlin_set_c01, MaterialMembers::m_c01)
TORCHFEA_MEMBER(MooneyRivlin, mooney_rivlin_get_kappa, mooney_rivlin_set_kappa, MaterialMembers::m_kappa)
torchfea_status torchfea_neo_hookean_get_mu(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return read_member<torchfea::DefinitionClass::NeoHookean, &torchfea::MaterialMembers::m_neo_hookean_mu>(
        p_call, p_out);
}
torchfea_status torchfea_neo_hookean_set_mu(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return write_member<torchfea::DefinitionClass::NeoHookean, &torchfea::MaterialMembers::m_neo_hookean_mu>(
        p_call, p_out);
}
torchfea_status torchfea_neo_hookean_set_shear_modulus(const torchfea_call *p_call,
                                                       torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto object = definition<torchfea::DefinitionClass::NeoHookean>(p_args, 2);
        const auto value = unpack(p_args.m_arguments[1]);
        object->write(&torchfea::MaterialMembers::m_neo_hookean_mu, torchfea::neo_parameter(value));
        return {};
    });
}
torchfea_status torchfea_neo_hookean_get_kappa(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return read_member<torchfea::DefinitionClass::NeoHookean,
                       &torchfea::MaterialMembers::m_neo_hookean_kappa>(p_call, p_out);
}
torchfea_status torchfea_neo_hookean_set_kappa(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return write_member<torchfea::DefinitionClass::NeoHookean,
                        &torchfea::MaterialMembers::m_neo_hookean_kappa>(p_call, p_out);
}
torchfea_status torchfea_neo_hookean_set_bulk_modulus(const torchfea_call *p_call,
                                                      torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto object = definition<torchfea::DefinitionClass::NeoHookean>(p_args, 2);
        const auto value = unpack(p_args.m_arguments[1]);
        object->write(&torchfea::MaterialMembers::m_neo_hookean_kappa, torchfea::neo_parameter(value));
        return {};
    });
}
TORCHFEA_MEMBER(Ogden, ogden_get_mu, ogden_set_mu, MaterialMembers::m_mu)
TORCHFEA_MEMBER(Ogden, ogden_get_alpha, ogden_set_alpha, MaterialMembers::m_alpha)
TORCHFEA_MEMBER(Ogden, ogden_get_kappa, ogden_set_kappa, MaterialMembers::m_kappa)
TORCHFEA_MEMBER(Part, part_get_nodes, part_set_nodes, PartMembers::m_nodes)
TORCHFEA_MEMBER(Part, part_get_exterior_surface, part_set_exterior_surface, PartMembers::m_exterior_surface)
TORCHFEA_MEMBER(Part, part_get_mid_pt_idxmap_torch, part_set_mid_pt_idxmap_torch,
                PartMembers::m_mid_pt_idxmap_torch)
TORCHFEA_MEMBER(Part, part_get_surfaces, part_set_surfaces, PartMembers::m_surfaces)
TORCHFEA_MEMBER(Part, part_get_elems, part_set_elems, PartMembers::m_elems)
TORCHFEA_MEMBER(Pressure, pressure_get_instance_name, pressure_set_instance_name,
                SelectionMembers::m_instance_name)
TORCHFEA_MEMBER(Pressure, pressure_get_surface_set, pressure_set_surface_set, LoadMembers::m_surface_set)
TORCHFEA_MEMBER(StaticImplicitSolver, static_implicit_solver_get_maximum_iteration,
                static_implicit_solver_set_maximum_iteration, SolverMembers::m_maximum_iteration)
TORCHFEA_MEMBER(StaticImplicitSolver, static_implicit_solver_get_tol_error,
                static_implicit_solver_set_tol_error, SolverMembers::m_tol_error)
TORCHFEA_MEMBER(StaticImplicitSolver, static_implicit_solver_get_initial_increment,
                static_implicit_solver_set_initial_increment, SolverMembers::m_initial_increment)
TORCHFEA_MEMBER(StaticImplicitSolver, static_implicit_solver_get_maximum_increment,
                static_implicit_solver_set_maximum_increment, SolverMembers::m_maximum_increment)
TORCHFEA_MEMBER(StaticImplicitSolver, static_implicit_solver_get_minimum_increment,
                static_implicit_solver_set_minimum_increment, SolverMembers::m_minimum_increment)
TORCHFEA_MEMBER(StaticImplicitSolver, static_implicit_solver_get_maximum_cutbacks,
                static_implicit_solver_set_maximum_cutbacks, SolverMembers::m_maximum_cutbacks)
TORCHFEA_MEMBER(StaticImplicitSolver, static_implicit_solver_get_cutback_factor,
                static_implicit_solver_set_cutback_factor, SolverMembers::m_cutback_factor)
TORCHFEA_MEMBER(StaticImplicitSolver, static_implicit_solver_get_growth_factor,
                static_implicit_solver_set_growth_factor, SolverMembers::m_growth_factor)
TORCHFEA_MEMBER(StaticImplicitSolver, static_implicit_solver_get_device, static_implicit_solver_set_device,
                SolverMembers::m_device)
TORCHFEA_MEMBER(Yeoh, yeoh_get_c1, yeoh_set_c1, MaterialMembers::m_c1)
TORCHFEA_MEMBER(Yeoh, yeoh_get_c2, yeoh_set_c2, MaterialMembers::m_c2)
TORCHFEA_MEMBER(Yeoh, yeoh_get_c3, yeoh_set_c3, MaterialMembers::m_c3)
TORCHFEA_MEMBER(Yeoh, yeoh_get_kappa, yeoh_set_kappa, MaterialMembers::m_kappa)
torchfea_status torchfea_reference_point_get_node(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return read_member<torchfea::DefinitionClass::ReferencePoint, &torchfea::ReferencePointMembers::m_node>(
        p_call, p_out);
}
torchfea_status torchfea_reference_point_set_node(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto object = definition<torchfea::DefinitionClass::ReferencePoint>(p_args, 2);
        const auto value = unpack(p_args.m_arguments[1]);
        torchfea::set_reference_node(*object, value);
        return {};
    });
}
#undef TORCHFEA_MEMBER
#undef TORCHFEA_MEMBER_SELECTOR

torchfea_status torchfea_part_get_node_set(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Part>(p_args, 2);
        return fields->index_set(&torchfea::MeshSetsMembers::m_set_nodes,
                                 unpack(p_args.m_arguments[1]).toStringRef());
    });
}

torchfea_status torchfea_part_set_node_set(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Part>(p_args, 3);
        fields->set_index_set(&torchfea::MeshSetsMembers::m_set_nodes,
                              unpack(p_args.m_arguments[1]).toStringRef(), unpack(p_args.m_arguments[2]).toTensor());
        return {};
    });
}

torchfea_status torchfea_part_list_node_set_names(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Part>(p_args, 1);
        return fields->index_names(&torchfea::MeshSetsMembers::m_set_nodes);
    });
}

torchfea_status torchfea_part_erase_node_set(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Part>(p_args, 2);
        fields->erase_index_set(&torchfea::MeshSetsMembers::m_set_nodes,
                                unpack(p_args.m_arguments[1]).toStringRef());
        return {};
    });
}

torchfea_status torchfea_part_replace_set_nodes(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Part>(p_args, 2);
        fields->write(&torchfea::MeshSetsMembers::m_set_nodes,
                      unpack(p_args.m_arguments[1], c10::getTypePtr<torchfea::IndexTables>()));
        return {};
    });
}

torchfea_status torchfea_part_get_element_set(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Part>(p_args, 2);
        return fields->index_set(&torchfea::MeshSetsMembers::m_set_elements,
                                 unpack(p_args.m_arguments[1]).toStringRef());
    });
}

torchfea_status torchfea_part_set_element_set(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Part>(p_args, 3);
        fields->set_index_set(&torchfea::MeshSetsMembers::m_set_elements,
                              unpack(p_args.m_arguments[1]).toStringRef(), unpack(p_args.m_arguments[2]).toTensor());
        return {};
    });
}

torchfea_status torchfea_part_list_element_set_names(const torchfea_call *p_call,
                                                     torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Part>(p_args, 1);
        return fields->index_names(&torchfea::MeshSetsMembers::m_set_elements);
    });
}

torchfea_status torchfea_part_erase_element_set(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Part>(p_args, 2);
        fields->erase_index_set(&torchfea::MeshSetsMembers::m_set_elements,
                                unpack(p_args.m_arguments[1]).toStringRef());
        return {};
    });
}

torchfea_status torchfea_part_replace_set_elements(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Part>(p_args, 2);
        fields->write(&torchfea::MeshSetsMembers::m_set_elements,
                      unpack(p_args.m_arguments[1], c10::getTypePtr<torchfea::IndexTables>()));
        return {};
    });
}

torchfea_status torchfea_base_element_get_material_rows(const torchfea_call *p_call,
                                                        torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::BaseElement>(p_args, 2);
        return fields->index_set(&torchfea::MeshSetsMembers::m_material_element_indices,
                                 unpack(p_args.m_arguments[1]).toStringRef());
    });
}

torchfea_status torchfea_base_element_set_material_rows(const torchfea_call *p_call,
                                                        torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::BaseElement>(p_args, 3);
        fields->set_index_set(&torchfea::MeshSetsMembers::m_material_element_indices,
                              unpack(p_args.m_arguments[1]).toStringRef(), unpack(p_args.m_arguments[2]).toTensor());
        return {};
    });
}

torchfea_status torchfea_base_element_list_material_rows_names(const torchfea_call *p_call,
                                                               torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::BaseElement>(p_args, 1);
        return fields->index_names(&torchfea::MeshSetsMembers::m_material_element_indices);
    });
}

torchfea_status torchfea_base_element_erase_material_rows(const torchfea_call *p_call,
                                                          torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::BaseElement>(p_args, 2);
        fields->erase_index_set(&torchfea::MeshSetsMembers::m_material_element_indices,
                                unpack(p_args.m_arguments[1]).toStringRef());
        return {};
    });
}

torchfea_status torchfea_base_element_replace_material_element_indices(const torchfea_call *p_call,
                                                                       torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::BaseElement>(p_args, 2);
        fields->write(&torchfea::MeshSetsMembers::m_material_element_indices,
                      unpack(p_args.m_arguments[1], c10::getTypePtr<torchfea::IndexTables>()));
        return {};
    });
}

torchfea_status torchfea_surfaces_list_names(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Surfaces>(p_args, 1);
        return fields->face_names();
    });
}

torchfea_status torchfea_surfaces_erase(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Surfaces>(p_args, 2);
        fields->erase_face(unpack(p_args.m_arguments[1]).toStringRef());
        return {};
    });
}

torchfea_status torchfea_surfaces_get_connectivity(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Surfaces>(p_args, 1);
        return fields->read(&torchfea::SurfaceMembers::m_connectivity);
    });
}

torchfea_status torchfea_surfaces_set_connectivity(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Surfaces>(p_args, 2);
        fields->set_connectivity(unpack(p_args.m_arguments[1], c10::getTypePtr<torchfea::SurfaceConnectivity>())
                                     .to<torchfea::SurfaceConnectivity>());
        return {};
    });
}

torchfea_status torchfea_surfaces_append_connectivity(const torchfea_call *p_call,
                                                      torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Surfaces>(p_args, 3);
        fields->append_connectivity(
            unpack(p_args.m_arguments[1], c10::getTypePtr<std::string>()).to<std::string>(),
            unpack(p_args.m_arguments[2], c10::getTypePtr<at::Tensor>()).to<at::Tensor>());
        return {};
    });
}

torchfea_status torchfea_surfaces_replace_faces(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Surfaces>(p_args, 2);
        fields->set_faces(
            unpack(p_args.m_arguments[1], c10::getTypePtr<torchfea::FaceTables>()).to<torchfea::FaceTables>());
        return {};
    });
}

torchfea_status torchfea_surfaces_get_face(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Surfaces>(p_args, 2);
        return fields->faces(unpack(p_args.m_arguments[1], c10::getTypePtr<std::string>()).to<std::string>());
    });
}

torchfea_status torchfea_surfaces_set_face(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Surfaces>(p_args, 3);
        fields->set_face(unpack(p_args.m_arguments[1], c10::getTypePtr<std::string>()).to<std::string>(),
                         unpack(p_args.m_arguments[2], c10::getTypePtr<torchfea::FaceSelection>())
                             .to<torchfea::FaceSelection>());
        return {};
    });
}

torchfea_status torchfea_part_get_midpoint(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Part>(p_args, 2);
        return fields->midpoint(unpack(p_args.m_arguments[1], c10::getTypePtr<torchfea::DefinitionFields::Edge>())
                                    .to<torchfea::DefinitionFields::Edge>());
    });
}

torchfea_status torchfea_part_list_midpoints(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Part>(p_args, 1);
        return fields->midpoint_keys();
    });
}

torchfea_status torchfea_part_set_midpoint(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Part>(p_args, 3);
        fields->set_midpoint(unpack(p_args.m_arguments[1], c10::getTypePtr<torchfea::DefinitionFields::Edge>())
                                 .to<torchfea::DefinitionFields::Edge>(),
                             unpack(p_args.m_arguments[2], c10::getTypePtr<std::optional<int64_t>>())
                                 .to<std::optional<int64_t>>());
        return {};
    });
}

torchfea_status torchfea_part_replace_midpoints(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Part>(p_args, 2);
        fields->set_midpoints(unpack(p_args.m_arguments[1], c10::getTypePtr<at::Tensor>()).to<at::Tensor>());
        return {};
    });
}

torchfea_status torchfea_part_get_named_surface(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto fields = definition<torchfea::DefinitionClass::Part>(p_args, 2);
        return fields->named_surface(
            unpack(p_args.m_arguments[1], c10::getTypePtr<std::string>()).to<std::string>());
    });
}

torchfea_status torchfea_materials_base_get_parameters(const torchfea_call *p_call,
                                                       torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        return torchfea::material_parameters(*definition<torchfea::DefinitionClass::MaterialsBase>(p_args, 1));
    });
}

namespace
{
    /// Unpacks a constructor argument according to the type declared by its native initializer.
    template <class T> auto constructor_argument(const torchfea_value &p_value)
    {
        using Arg = std::remove_cvref_t<T>;
        if constexpr (std::is_same_v<Arg, Value>)
            return unpack(p_value);
        else
            return unpack(p_value, c10::getTypePtr<Arg>()).template to<Arg>();
    }

    /// Validates the receiver, then publishes all base and concrete fields together.
    template <torchfea::DefinitionClass Owner, class... Args, size_t... Index>
    torchfea_status initialize_definition(const torchfea_call *p_call, torchfea_value_result **p_out,
                                          void (*p_init)(torchfea::DefinitionFields &, Args...),
                                          std::index_sequence<Index...>)
    {
        return invoke(p_call, p_out, [&](const torchfea_call &p_args) -> Value {
            const auto object = definition<Owner>(p_args, sizeof...(Args) + 1);
            object->initialize([&](torchfea::DefinitionFields &p_fields) {
                torchfea::initialize_base_members(p_fields);
                if (p_init)
                    p_init(p_fields, constructor_argument<Args>(p_args.m_arguments[1 + Index])...);
            });
            return {};
        });
    }

    /// Selects the initializer at compile time and exposes its argument count to the C boundary.
    template <torchfea::DefinitionClass Owner, class... Args>
    torchfea_status initialize_definition(const torchfea_call *p_call, torchfea_value_result **p_out,
                                          void (*p_init)(torchfea::DefinitionFields &, Args...) = nullptr)
    {
        return initialize_definition<Owner>(p_call, p_out, p_init, std::index_sequence_for<Args...>{});
    }
}

torchfea_status torchfea_part_prepare(const torchfea_call *p_call, torchfea_value_result **p_output)
{
    return invoke(p_call, p_output, [](const torchfea_call &p_args) -> Value {
        const auto part = definition<torchfea::DefinitionClass::Part>(p_args, 1);
        torchfea::prepare_part(*part);
        return {};
    });
}

torchfea_status torchfea_element_3_d_prepare(const torchfea_call *p_call, torchfea_value_result **p_output)
{
    return invoke(p_call, p_output, [](const torchfea_call &p_args) -> Value {
        const auto element = definition<torchfea::DefinitionClass::Element3D>(p_args, 2);
        const auto nodes = constructor_argument<at::Tensor>(p_args.m_arguments[1]);
        torchfea::Element_3D::prepare_definition(*element, nodes);
        return {};
    });
}

torchfea_status torchfea_base_obj_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::BaseObj>(p_call, p_out);
}

torchfea_status torchfea_base_load_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::BaseLoad>(p_call, p_out);
}

torchfea_status torchfea_continuous_load_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::ContinuousLoad>(p_call, p_out);
}

torchfea_status torchfea_body_force_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::BodyForce>(p_call, p_out,
        +[](torchfea::DefinitionFields &p_fields, const std::string &p_instance,
            const std::string &p_element, const Value &p_density) {
            p_fields.write(&torchfea::BodyForceMembers::m_instance_name, p_instance);
            p_fields.write(&torchfea::BodyForceMembers::m_element_name, p_element);
            p_fields.set_load_parameters(p_density.isNone() ? Value(at::tensor({0., 0., -9.81e-6}, at::kDouble))
                                                            : p_density);
        });
}

torchfea_status torchfea_pressure_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::Pressure>(p_call, p_out,
        +[](torchfea::DefinitionFields &p_fields, const std::string &p_instance,
            const std::string &p_surface, const Value &p_pressure) {
            p_fields.write(&torchfea::SelectionMembers::m_instance_name, p_instance);
            p_fields.write(&torchfea::LoadMembers::m_surface_set, p_surface);
            p_fields.set_load_parameters(p_pressure);
        });
}

torchfea_status torchfea_concentrate_force_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::ConcentrateForce>(p_call, p_out,
        +[](torchfea::DefinitionFields &p_fields, const std::string &p_reference_point, const Value &p_force) {
            p_fields.write(&torchfea::SelectionMembers::m_rp_name, p_reference_point);
            p_fields.set_load_parameters(p_force);
        });
}

torchfea_status torchfea_moment_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::Moment>(p_call, p_out,
        +[](torchfea::DefinitionFields &p_fields, const std::string &p_reference_point, const Value &p_moment) {
            p_fields.write(&torchfea::SelectionMembers::m_rp_name, p_reference_point);
            p_fields.set_load_parameters(p_moment);
        });
}

torchfea_status torchfea_penalty_dof_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::PenaltyDoF>(p_call, p_out,
        +[](torchfea::DefinitionFields &p_fields, const std::string &p_object_name, int64_t p_local_dof,
            const Value &p_target, const Value &p_stiffness, const std::string &p_object_type) {
            TORCH_CHECK_INDEX(p_local_dof >= 0, "Penalty DOF must be nonnegative");
            TORCH_CHECK_VALUE(p_object_type == "auto" || p_object_type == "instance" || p_object_type == "rp",
                              "Invalid penalty object type ", p_object_type);
            p_fields.write(&torchfea::PenaltyDoFMembers::m_object_name, p_object_name);
            p_fields.write(&torchfea::PenaltyDoFMembers::m_object_type, p_object_type);
            p_fields.write(&torchfea::PenaltyDoFMembers::m_local_dof, p_local_dof);
            p_fields.set_load_parameters(at::stack({torchfea::numeric_tensor(p_stiffness, at::kDouble).reshape({}),
                                                   torchfea::numeric_tensor(p_target, at::kDouble).reshape({})}));
        });
}

torchfea_status torchfea_spring_rp_rp_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::SpringRpRp>(p_call, p_out,
        +[](torchfea::DefinitionFields &p_fields, const std::string &p_first, const std::string &p_second,
            const Value &p_stiffness, const Value &p_rest_length) {
            p_fields.write(&torchfea::SelectionMembers::m_rp_name, p_first);
            p_fields.write(&torchfea::SelectionMembers::m_second_rp_name, p_second);
            const auto rest_length = p_rest_length.isNone() ? Value(-1.) : p_rest_length;
            p_fields.set_load_parameters(at::stack({torchfea::numeric_tensor(p_stiffness, at::kDouble).reshape({}),
                                                   torchfea::numeric_tensor(rest_length, at::kDouble).reshape({})}));
        });
}

torchfea_status torchfea_spring_rp_point_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::SpringRpPoint>(p_call, p_out,
        +[](torchfea::DefinitionFields &p_fields, const std::string &p_first, const Value &p_anchor,
            const Value &p_stiffness, const Value &p_rest_length) {
            p_fields.write(&torchfea::SelectionMembers::m_rp_name, p_first);
            const auto rest_length = p_rest_length.isNone() ? Value(-1.) : p_rest_length;
            const auto properties = at::stack({torchfea::numeric_tensor(p_stiffness, at::kDouble).reshape({}),
                                               torchfea::numeric_tensor(rest_length, at::kDouble).reshape({})});
            p_fields.set_load_parameters(at::cat({properties, torchfea::numeric_tensor(p_anchor, at::kDouble).reshape({3})}));
        });
}

torchfea_status torchfea_boundary_condition_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::BoundaryCondition>(
        p_call, p_out, torchfea::initialize_boundary_condition);
}

torchfea_status torchfea_boundary_condition_rp_init(const torchfea_call *p_call,
                                                    torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::BoundaryConditionRP>(
        p_call, p_out, torchfea::initialize_boundary_condition_rp);
}

torchfea_status torchfea_couple_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::Couple>(p_call, p_out,
                                                                    torchfea::initialize_couple);
}

torchfea_status torchfea_reference_point_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::ReferencePoint>(
        p_call, p_out, torchfea::initialize_reference_point);
}

torchfea_status torchfea_instance_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::Instance>(p_call, p_out,
                                                                      torchfea::initialize_instance);
}

torchfea_status torchfea_surfaces_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::Surfaces>(p_call, p_out,
                                                                      torchfea::initialize_surfaces);
}

torchfea_status torchfea_part_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::Part>(p_call, p_out, torchfea::initialize_part);
}

torchfea_status torchfea_base_element_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::BaseElement>(p_call, p_out,
                                                                         torchfea::initialize_base_element);
}

torchfea_status torchfea_neo_hookean_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::NeoHookean>(p_call, p_out,
                                                                        torchfea::initialize_neo_hookean);
}

torchfea_status torchfea_linear_elastic_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::LinearElastic>(
        p_call, p_out, torchfea::initialize_linear_elastic);
}

torchfea_status torchfea_mooney_rivlin_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::MooneyRivlin>(p_call, p_out,
                                                                          torchfea::initialize_mooney_rivlin);
}

torchfea_status torchfea_yeoh_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::Yeoh>(p_call, p_out, torchfea::initialize_yeoh);
}

torchfea_status torchfea_gent_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::Gent>(p_call, p_out, torchfea::initialize_gent);
}

torchfea_status torchfea_arruda_boyce_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::ArrudaBoyce>(p_call, p_out,
                                                                         torchfea::initialize_arruda_boyce);
}

torchfea_status torchfea_ogden_init(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::Ogden>(p_call, p_out, torchfea::initialize_ogden);
}

torchfea_status torchfea_static_implicit_solver_init(const torchfea_call *p_call,
                                                     torchfea_value_result **p_out)
{
    return initialize_definition<torchfea::DefinitionClass::StaticImplicitSolver>(
        p_call, p_out, torchfea::initialize_static_implicit_solver);
}

torchfea_status torchfea_base_load_get_parameters(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto load = definition<torchfea::DefinitionClass::BaseLoad>(p_args, 1);
        return load->load_parameters();
    });
}

torchfea_status torchfea_base_load_set_parameters(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto load = definition<torchfea::DefinitionClass::BaseLoad>(p_args, 2);
        load->set_load_parameters(unpack(p_args.m_arguments[1]));
        return {};
    });
}

torchfea_status torchfea_body_force_get_force_density(const torchfea_call *p_call,
                                                      torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto object = definition<torchfea::DefinitionClass::BodyForce>(p_args, 1);
        return object->load_parameters();
    });
}

torchfea_status torchfea_body_force_set_force_density(const torchfea_call *p_call,
                                                      torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto object = definition<torchfea::DefinitionClass::BodyForce>(p_args, 2);
        object->set_load_parameters(unpack(p_args.m_arguments[1]));
        return {};
    });
}

torchfea_status torchfea_pressure_get_pressure(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto object = definition<torchfea::DefinitionClass::Pressure>(p_args, 1);
        return object->load_parameters();
    });
}

torchfea_status torchfea_pressure_set_pressure(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto object = definition<torchfea::DefinitionClass::Pressure>(p_args, 2);
        object->set_load_parameters(unpack(p_args.m_arguments[1]));
        return {};
    });
}

torchfea_status torchfea_concentrate_force_get_force(const torchfea_call *p_call,
                                                     torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto object = definition<torchfea::DefinitionClass::ConcentrateForce>(p_args, 1);
        return object->load_parameters();
    });
}

torchfea_status torchfea_concentrate_force_set_force(const torchfea_call *p_call,
                                                     torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto object = definition<torchfea::DefinitionClass::ConcentrateForce>(p_args, 2);
        object->set_load_parameters(unpack(p_args.m_arguments[1]));
        return {};
    });
}

torchfea_status torchfea_moment_get_moment(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto object = definition<torchfea::DefinitionClass::Moment>(p_args, 1);
        return object->load_parameters();
    });
}

torchfea_status torchfea_moment_set_moment(const torchfea_call *p_call, torchfea_value_result **p_out)
{
    return invoke(p_call, p_out, [](const torchfea_call &p_args) -> Value {
        const auto object = definition<torchfea::DefinitionClass::Moment>(p_args, 2);
        object->set_load_parameters(unpack(p_args.m_arguments[1]));
        return {};
    });
}

namespace torchfea
{
    namespace
    {
        using BoundFlags = c10::Dict<std::string, bool>;
        using BoundLoads = c10::Dict<std::string, Tensor>;
        using BoundWorkCondition = std::tuple<BoundFlags, BoundFlags, BoundFlags, BoundFlags, BoundLoads>;

        /// Exposes the work condition through the existing binding schema.
        /// @param[in] p_assembly Model whose work conditions are captured.
        /// @return Activation dictionaries followed by named tensors in registration order.
        BoundWorkCondition get_work_conditions(const c10::intrusive_ptr<Assembly> &p_assembly)
        {
            const auto conditions = p_assembly->get_work_conditions();
            const auto pack = [](const WorkCondition::Flags &p_flags) {
                BoundFlags result;
                for (const auto &[name, enabled] : p_flags)
                    result.insert(name, enabled);
                return result;
            };
            BoundLoads loads;
            for (const auto &[name, value] : conditions.m_load_info)
                loads.insert(name, value);
            return {pack(conditions.m_ins_enabled), pack(conditions.m_load_enabled),
                    pack(conditions.m_constraint_enabled), pack(conditions.m_boundary_enabled), std::move(loads)};
        }

        /// Restores work conditions from the existing binding schema.
        /// @param[in,out] p_assembly Assembly whose work conditions are replaced.
        /// @param[in] p_fields Activation flags and named load values supplied by the caller.
        /// @return Whether the independent coordinate map needs to be refreshed.
        bool set_work_conditions(const c10::intrusive_ptr<Assembly> &p_assembly,
                                 const BoundWorkCondition &p_fields)
        {
            const auto unpack = [](const BoundFlags &p_flags) {
                WorkCondition::Flags result;
                for (const auto &item : p_flags)
                    result.emplace(item.key(), item.value());
                return result;
            };
            const auto &[instances, loads, constraints, boundaries, values] = p_fields;
            WorkCondition conditions;
            conditions.m_ins_enabled = unpack(instances);
            conditions.m_load_enabled = unpack(loads);
            conditions.m_constraint_enabled = unpack(constraints);
            conditions.m_boundary_enabled = unpack(boundaries);
            conditions.m_load_info.reserve(values.size());
            for (const auto &item : values)
                conditions.m_load_info.emplace_back(item.key(), item.value());
            return p_assembly->set_work_conditions(conditions);
        }
    } // namespace

    TORCH_LIBRARY_FRAGMENT(torchfea, m)
    {
        auto fields = m.class_<DefinitionFields>("DefinitionFields");
        auto objects = m.class_<DefinitionRegistry>("DefinitionRegistry");
        fields.def(torch::init<std::string>())
            .def("named_surface", &DefinitionFields::named_surface)
            .def("set_connectivity", &DefinitionFields::set_connectivity)
            .def("append_connectivity", &DefinitionFields::append_connectivity)
            .def("set_faces", &DefinitionFields::set_faces)
            .def("faces", &DefinitionFields::faces)
            .def("set_face", &DefinitionFields::set_face)
            .def("set_midpoints", &DefinitionFields::set_midpoints)
            .def("midpoint_keys", &DefinitionFields::midpoint_keys)
            .def("midpoint", &DefinitionFields::midpoint)
            .def("set_midpoint", &DefinitionFields::set_midpoint)
            .def("class_name",
                 [](const c10::intrusive_ptr<DefinitionFields> &p_fields) { return p_fields->m_type; })
            .def("set_indices", &DefinitionFields::set_indices)
            .def("names", &DefinitionFields::names)
            .def("get", &DefinitionFields::get)
            .def("set", &DefinitionFields::set)
            .def("set_tables", &DefinitionFields::set_tables)
            .def("material_contributions", &DefinitionFields::material_contributions)
            .def("merge_blocks", &DefinitionFields::merge_blocks)
            .def("elevate_blocks", &DefinitionFields::elevate_blocks)
            .def("surface_cells", &DefinitionFields::surface_cells)
            .def("table_names", &DefinitionFields::table_names)
            .def("table", &DefinitionFields::table)
            .def("set_table", &DefinitionFields::set_table)
            .def("erase_table", &DefinitionFields::erase_table)
            .def("children", &DefinitionFields::children)
            .def("set_children", &DefinitionFields::set_children)
            .def("copy_fields", &DefinitionFields::copy)
            .def("identity", &DefinitionFields::identity);
        objects.def(torch::init<>())
            .def("names", &DefinitionRegistry::names)
            .def("size", &DefinitionRegistry::size)
            .def("contains", &DefinitionRegistry::contains)
            .def("get", &DefinitionRegistry::get)
            .def("add", &DefinitionRegistry::add)
            .def("replace", &DefinitionRegistry::replace)
            .def("erase", &DefinitionRegistry::erase);
        m.class_<Assembly>("Assembly")
            .def(torch::init<>())
            .def("registry", [](const c10::intrusive_ptr<Assembly> &p_assembly, const std::string &p_kind) {
                using Getter = c10::intrusive_ptr<DefinitionRegistry> (Assembly::*)() const;
                constexpr std::pair<std::string_view, Getter> registries[] = {
                    {"part", &Assembly::get_parts},
                    {"instance", &Assembly::get_instances},
                    {"load", &Assembly::get_loads},
                    {"boundary", &Assembly::get_boundaries},
                    {"constraint", &Assembly::get_constraints},
                    {"rp", &Assembly::get_reference_points},
                };
                for (const auto &[kind, get] : registries)
                    if (kind == p_kind)
                        return ((*p_assembly).*get)();
                TORCH_CHECK_VALUE(false, "Unknown assembly namespace: ", p_kind);
            })
            .def("resolve", &Assembly::resolve)
            .def("initialize", [](const c10::intrusive_ptr<Assembly> &p_assembly) {
                p_assembly->initialize();
                return share_tensor_assembly(p_assembly->analysis_copy());
            })
            .def("refresh_coordinates", [](const c10::intrusive_ptr<Assembly> &p_assembly) {
                p_assembly->refresh_coordinates();
                return share_tensor_assembly(p_assembly->analysis_copy());
            })
            .def("link_instance_parts", &Assembly::link_instance_parts)
            .def("snapshot", [](const c10::intrusive_ptr<Assembly> &p_assembly,
                                const std::optional<Tensor> &p_load_parameters) {
                return share_tensor_assembly(p_assembly->snapshot(p_load_parameters));
            })
            .def("expand", &Assembly::_GC2RGC)
            .def("reduce", &Assembly::_RGC2GC)
            .def("retained_dofs", &Assembly::retained_dofs)
            .def("work_conditions", &get_work_conditions)
            .def("set_work_conditions", &set_work_conditions)
            .def("offsets", &Assembly::offsets)
            .def("coordinates", &Assembly::coordinates)
            .def("generalized_coordinates", &Assembly::generalized_coordinates)
            .def("set_generalized_coordinates", &Assembly::set_generalized_coordinates)
            .def("variables", &Assembly::variables);
    }
} // namespace torchfea
