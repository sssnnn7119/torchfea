"""Explicit adapters for synchronous C callbacks and dependent-length Tensor arrays."""
import ctypes as ct
import sys

from ._library import (ApplyCallback, ObjectiveCallback, _Owned, _borrowed, _check,
                       _invoke, _tensor_owner, _tensor_value, get_library)


def _strings(p_names):
    encoded = [name.encode('utf-8') for name in p_names]
    return (ct.c_char_p * len(encoded))(*encoded)


def _tensor_inputs(p_values):
    owners = [_tensor_owner(value) for value in p_values]
    if any(owner is None for owner in owners):
        raise TypeError('Tensor collections cannot contain None.')
    pointers = (ct.c_void_p * len(owners))(*(owner.m_pointer for owner in owners))
    return owners, pointers


def _tensor_outputs(p_pointers):
    library = get_library()
    owners = [_Owned(pointer, library, 'torchfea_destroy_tensor') for pointer in p_pointers]
    return [_tensor_value(owner.m_pointer) for owner in owners]


def _sensitivity(p_function, p_solver, p_results, p_design, p_names, p_apply, p_objective, p_multistep):
    from ._classes import StaticImplicitSolver, StaticResult
    if not isinstance(p_solver, StaticImplicitSolver) or not all(isinstance(item, StaticResult) for item in p_results):
        raise TypeError('Sensitivity requires a static solver and static result objects.')
    if not callable(p_apply) or not callable(p_objective):
        raise TypeError('Sensitivity apply and objective arguments must be callable.')
    library = get_library()
    exception = []

    @ApplyCallback
    def apply(p_assembly, p_leaf, p_user_data):
        try:
            p_apply(_borrowed('Assembly', p_assembly), _tensor_value(p_leaf))
            return 0
        except BaseException:
            exception.append(sys.exc_info())
            return 4

    @ObjectiveCallback
    def objective(p_raw_results, p_count, p_assembly, p_user_data, p_out_objective):
        p_out_objective[0] = None
        try:
            states = [_borrowed('StaticResult', p_raw_results[index]) for index in range(p_count)]
            value = p_objective(states if p_multistep else states[0], _borrowed('Assembly', p_assembly))
            owner = _tensor_owner(value)
            if owner is None:
                raise TypeError('A sensitivity objective must return a scalar torch.Tensor.')
            p_out_objective[0] = owner.release()
            return 0
        except BaseException:
            exception.append(sys.exc_info())
            return 4

    design = _tensor_owner(p_design)
    if design is None:
        raise TypeError('Sensitivity requires a design torch.Tensor.')
    names = _strings(p_names)
    output = ct.c_void_p()
    arguments = [p_solver._borrow()]
    if p_multistep:
        states = (ct.c_void_p * len(p_results))(*(value._borrow() for value in p_results))
        arguments.extend((states, len(p_results)))
    else:
        arguments.append(p_results[0]._borrow())
    arguments.append(design.m_pointer)
    if 'jacobian' in p_function:
        arguments.extend((names, len(p_names)))
    arguments.extend((apply, objective, None, ct.byref(output)))
    status = getattr(library, p_function)(*arguments)
    if exception:
        _, error, traceback = exception[0]
        raise error.with_traceback(traceback)
    _check(library, status)
    owner = _Owned(output.value, library, 'torchfea_destroy_tensor')
    return _tensor_value(owner.m_pointer)


def _special_call(p_function, *p_values):
    library = get_library()
    function = getattr(library, p_function)
    if p_function.endswith('Part_add_surface_set'):
        part, name, faces = p_values
        owners, labels = _tensor_inputs([labels for labels, _ in faces])
        indices = (ct.c_int64 * len(faces))(*(face for _, face in faces))
        _check(library, function(part._borrow(), name.encode('utf-8'), labels, indices, len(faces)))
        return None
    if p_function.endswith('Part_convert_linear_to_quadratic_elements'):
        part, names, new_names, update = p_values
        if new_names and len(names) != len(new_names):
            raise ValueError('Replacement names must be empty or match the block count.')
        _check(library, function(part._borrow(), _strings(names), _strings(new_names) if new_names else None,
                                 len(names), update))
        return None
    if p_function.endswith('Assembly_gc_to_rgc'):
        assembly, gc = p_values
        count = assembly.get_rgc_count()
        coordinates = _tensor_owner(gc)
        output = (ct.c_void_p * count)()
        _check(library, function(assembly._borrow(), coordinates.m_pointer, count, output))
        return _tensor_outputs(output)
    if p_function.endswith('StaticImplicitSolver_get_vjp'):
        solver, result, objective, inputs, retain, order = p_values
        from ._classes import StaticResult
        if not isinstance(result, StaticResult):
            raise TypeError('The result must be a StaticResult object.')
        loss = _tensor_owner(objective)
        owners, arguments = _tensor_inputs(inputs)
        outputs = (ct.c_void_p * len(inputs))()
        _check(library, function(solver._borrow(), result._borrow(), loss.m_pointer, arguments,
                                 len(inputs), retain, order, outputs))
        return _tensor_outputs(outputs)
    if p_function.endswith('StaticImplicitSolver_get_sensitivity'):
        solver, result, design, apply, objective = p_values
        return _sensitivity(p_function, solver, [result], design, (), apply, objective, False)
    if p_function.endswith('StaticImplicitSolver_get_jacobian_sensitivity'):
        solver, result, design, names, apply, objective = p_values
        return _sensitivity(p_function, solver, [result], design, names, apply, objective, False)
    if p_function.endswith('StaticImplicitSolver_get_jacobian_sensitivity_multistep'):
        solver, results, design, names, apply, objective = p_values
        return _sensitivity(p_function, solver, results, design, names, apply, objective, True)
    raise NotImplementedError(p_function)
