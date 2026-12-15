"""Check a Python -> C -> Python autograd round trip using the same LibTorch."""

import ctypes as ct
import sys


def verify_graph(library, device="cpu"):
    # Let Windows PyTorch register its DLL directory. On Linux, resolve the
    # compiler runtime of the C library before importing Conda extensions.
    if sys.platform == "win32":
        import torch
    api = ct.CDLL(library)
    import torch

    aoti = getattr(torch._C, "_aoti", None)
    if not all(
        hasattr(aoti, key)
        for key in (
            "unsafe_alloc_void_ptr_from_tensor",
            "alloc_tensor_by_stealing_from_void_ptr",
        )
    ):
        sys.exit(77)

    api.torchfea_function_Error_get_last_error.restype = ct.c_char_p
    tensor_in = api.torchfea_function_Tensor_from_aten
    tensor_out = api.torchfea_function_Tensor_to_aten
    square = api.torchfea_function_Tensor_square
    release = api.torchfea_destroy_Tensor
    release.argtypes = [ct.c_void_p]
    release.restype = None
    for function in (tensor_in, tensor_out, square):
        function.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
        function.restype = ct.c_int

    def call(function, source):
        result = ct.c_void_p()
        if function(source, ct.byref(result)):
            raise RuntimeError(api.torchfea_function_Error_get_last_error().decode())
        return result

    pointer = ct.pythonapi.PyCapsule_GetPointer
    pointer.argtypes = [ct.py_object, ct.c_char_p]
    pointer.restype = ct.c_void_p
    capsule = ct.pythonapi.PyCapsule_New
    capsule.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_void_p]
    capsule.restype = ct.py_object

    x = torch.tensor(
        [1.0, 2.0, 3.0], device=device, dtype=torch.float64, requires_grad=True
    )
    source = aoti.unsafe_alloc_void_ptr_from_tensor(3 * x)
    original = call(tensor_in, pointer(source, None))
    squared = call(square, original)
    release(original)
    target = call(tensor_out, squared)
    release(squared)
    y = aoti.alloc_tensor_by_stealing_from_void_ptr(capsule(target, None, None))
    y.sum().backward()
    torch.testing.assert_close(y, 9 * x.square())
    torch.testing.assert_close(x.grad, 18 * x)


if __name__ == "__main__":
    verify_graph(*sys.argv[1:])
