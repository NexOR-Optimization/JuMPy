"""
The compiled-library (juliac) JuMP operations.

An "ops" object maps each Julia call either to the compiled shared library
(JuliacOps below, via ctypes) or to Julia through juliacall
(jumpy.bridge_juliacall.JuliaCallOps). Models call the ops directly; the
two implementations expose the same methods.
"""

from __future__ import annotations

import ctypes
import math
import sys


# The version of the C ABI that this package calls; see JuMPy.ABI_VERSION.
ABI_VERSION = 1

# The Julia runtime can only be initialized once per process.
_LIB = None
# The facade, e.g. "highs" for jumpy.highs, whose library libjumpy_<name> is loaded.
_LIB_NAME = None
# The DLL search directories added on Windows, kept open while the library is loaded.
_DLL_DIRECTORIES = []


def _default_paths(name):
    import os
    import platform

    import jumpy

    soext = {"Linux": ".so", "Darwin": ".dylib", "Windows": ".dll"}[platform.system()]
    lib_name = "libjumpy_" + name + soext
    # JuliaC bundles put the libraries in bin/ on Windows, next to the DLLs
    # they load.
    lib_dir = "bin" if platform.system() == "Windows" else "lib"
    # Installed layout: the bundle in jumpy/_backends/<name>, copied by
    # julia/build_backend.py, in this package or in another distribution
    # such as jumpy-opt-<name>; jumpy extends its __path__ to both.
    paths = [os.path.join(d, "_backends", name, lib_dir, lib_name) for d in jumpy.__path__]
    # Development layout: the bundle built from julia/backends/<name>.
    repo = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    bundle = os.path.join(repo, "julia", "backends", name, "build", "bundle")
    paths.append(os.path.join(bundle, lib_dir, lib_name))
    return paths


def _names_lib(path, name):
    import os

    return os.path.basename(path).startswith(f"libjumpy_{name}.")


def find_lib(name):
    """
    The compiled library _load_lib will use: $JUMPY_LIB if set (authoritative
    even if the file is missing — loading it errors rather than falling back),
    else the first default location that exists, else None.
    """
    import os

    if "JUMPY_LIB" in os.environ:
        path = os.environ["JUMPY_LIB"]
        return path if _names_lib(path, name) else None
    return next((p for p in _default_paths(name) if os.path.exists(p)), None)


def _load_lib(name):
    import os

    global _LIB_NAME
    if _LIB is not None:
        if name != _LIB_NAME:
            raise RuntimeError(
                f"jumpy.{_LIB_NAME} is already loaded. Use one compiled backend per "
                f"process; restart Python to switch to jumpy.{name}."
            )
        return _LIB
    path = find_lib(name)
    if path is None and "JUMPY_LIB" in os.environ:
        raise FileNotFoundError(
            f"JUMPY_LIB points to {os.environ['JUMPY_LIB']}, "
            f"but jumpy.{name} needs libjumpy_{name}"
        )
    if path is None:
        raise FileNotFoundError(
            "Could not find the compiled JuMPy backend library. Searched:\n  "
            + "\n  ".join(_default_paths(name)) + "\nEither:\n"
            f"  1. Install the pre-built wheel: pip install jumpy-opt-{name}\n"
            "  2. Build it locally: see julia/README.md\n"
            "  3. Use JuliaCall: import jumpy.juliacall as jp\n"
        )
    if not os.path.exists(path):
        raise FileNotFoundError(f"JUMPY_LIB points to a missing file: {path}")
    lib = _init_lib(path)
    _LIB_NAME = name
    return lib


# Optimizer attribute setters by Python value type. bool is checked before int,
# its base class.
_ATTRIBUTE_SETTERS = {
    bool: ("jumpy_set_bool_attribute", ctypes.c_int),
    int: ("jumpy_set_int_attribute", ctypes.c_longlong),
    float: ("jumpy_set_float_attribute", ctypes.c_double),
    str: ("jumpy_set_string_attribute", ctypes.c_char_p),
}


def _init_lib(path):
    global _LIB
    juliacall = sys.modules.get("juliacall")
    if juliacall is not None and juliacall.CONFIG.get("inited"):
        raise RuntimeError(
            "JuliaCall is already initialized. Use one JuMPy backend per process; "
            "restart Python to switch to a compiled backend."
        )
    if sys.platform == "win32":
        import os

        # Windows has no rpath: let it find the Julia DLLs next to the library.
        _DLL_DIRECTORIES.append(os.add_dll_directory(os.path.dirname(os.path.abspath(path))))
    # RTLD_GLOBAL so that libjulia symbols are visible process-wide,
    # which the Julia runtime requires.
    lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)

    # Check the new ABI before starting Julia; an older build must be rebuilt.
    try:
        lib.jumpy_variables.argtypes = [ctypes.c_void_p, ctypes.c_longlong]
        lib.jumpy_variables.restype = ctypes.c_void_p
        lib.jumpy_add_variable_constraints.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
        lib.jumpy_add_variable_constraints.restype = ctypes.c_int
        lib.jumpy_value.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.jumpy_value.restype = ctypes.c_double
        lib.jumpy_apply.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_longlong]
        lib.jumpy_apply.restype = ctypes.c_void_p
        lib.jumpy_integer_constant.argtypes = [ctypes.c_void_p, ctypes.c_longlong]
        lib.jumpy_integer_constant.restype = ctypes.c_void_p
        lib.jumpy_integer_iterator.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_longlong), ctypes.c_longlong]
        lib.jumpy_integer_iterator.restype = ctypes.c_void_p
        lib.jumpy_add_constraint.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
        lib.jumpy_add_constraint.restype = ctypes.c_void_p
        lib.jumpy_dual.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.jumpy_dual.restype = ctypes.c_double
        lib.jumpy_objective_value.argtypes = [ctypes.c_void_p]
        lib.jumpy_objective_value.restype = ctypes.c_double
        lib.jumpy_num_variables.argtypes = [ctypes.c_void_p]
        lib.jumpy_num_variables.restype = ctypes.c_longlong
        lib.jumpy_write_mof.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.jumpy_write_mof.restype = ctypes.c_int
        for name in ("jumpy_has_values", "jumpy_has_duals", "jumpy_termination_status"):
            query = getattr(lib, name)
            query.argtypes = [ctypes.c_void_p]
            query.restype = ctypes.c_int
        lib.jumpy_abi_version.argtypes = []
        lib.jumpy_abi_version.restype = ctypes.c_longlong
        lib.jumpy_registry.argtypes = []
        lib.jumpy_registry.restype = ctypes.c_char_p
        lib.jumpy_new_set.argtypes = [
            ctypes.c_longlong,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_longlong),
            ctypes.c_longlong,
        ]
        lib.jumpy_new_set.restype = ctypes.c_uint64
        lib.jumpy_free_set.argtypes = [ctypes.c_uint64]
        lib.jumpy_free_set.restype = ctypes.c_int
        lib.jumpy_set_time_limit_sec.argtypes = [ctypes.c_void_p, ctypes.c_double]
        lib.jumpy_set_time_limit_sec.restype = ctypes.c_int
        for name, value_type in _ATTRIBUTE_SETTERS.values():
            setter = getattr(lib, name)
            setter.argtypes = [ctypes.c_void_p, ctypes.c_char_p, value_type]
            setter.restype = ctypes.c_int
    except AttributeError:
        raise RuntimeError("Rebuild the JuMPy library: this build lacks the native JuMP API") from None

    # The Julia runtime functions. On Windows, a DLL only exports its own
    # functions, so they are looked up in libjulia, which it already loaded.
    julia = lib
    if sys.platform == "win32":
        import os

        julia = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(path)), "libjulia.dll"))
    julia.jl_is_initialized.argtypes = []
    julia.jl_is_initialized.restype = ctypes.c_int
    if julia.jl_is_initialized():
        raise RuntimeError("Julia is already initialized; start a fresh process for this backend")

    # Initialize the Julia runtime from the image embedded in the library.
    init = julia.jl_init_with_image_handle
    init.argtypes = [ctypes.c_void_p]
    init.restype = None
    init(lib._handle)
    version = lib.jumpy_abi_version()
    if version != ABI_VERSION:
        raise RuntimeError(
            f"{path} was built for version {version} of the JuMPy C ABI, but this "
            f"jumpy package expects version {ABI_VERSION}. Install matching versions."
        )

    c_longlong = ctypes.c_longlong
    c_int = ctypes.c_int
    c_double = ctypes.c_double
    c_void_p = ctypes.c_void_p
    p_double = ctypes.POINTER(c_double)

    # A model is an opaque pointer to a Julia object, valid until
    # jumpy_free_model. JuMP expressions are opaque pointers built with the
    # constructor entry points; they belong to the model and are freed
    # with it.
    lib.jumpy_new_model.argtypes = []
    lib.jumpy_new_model.restype = c_void_p
    lib.jumpy_free_model.argtypes = [c_void_p]
    lib.jumpy_free_model.restype = c_int
    lib.jumpy_constant.argtypes = [c_void_p, c_double]
    lib.jumpy_constant.restype = c_void_p
    lib.jumpy_iterator.argtypes = [c_void_p, p_double, c_longlong]
    lib.jumpy_iterator.restype = c_void_p
    lib.jumpy_float_array.argtypes = [c_void_p, p_double, c_longlong]
    lib.jumpy_float_array.restype = c_void_p
    lib.jumpy_set_objective_sense.argtypes = [c_void_p, c_int]
    lib.jumpy_set_objective_sense.restype = c_int
    lib.jumpy_set_objective_function.argtypes = [c_void_p, c_void_p]
    lib.jumpy_set_objective_function.restype = c_int
    lib.jumpy_optimize.argtypes = [c_void_p]
    lib.jumpy_optimize.restype = c_int
    # Arrays for vector-valued functions and sets, and nonlinear operators.
    p_longlong = ctypes.POINTER(c_longlong)
    p_void_p = ctypes.POINTER(c_void_p)
    lib.jumpy_constrained_variables.argtypes = [c_void_p, p_longlong, c_longlong, ctypes.c_uint64]
    lib.jumpy_constrained_variables.restype = c_void_p
    lib.jumpy_getindex.argtypes = [c_void_p, c_void_p, p_longlong, p_longlong, c_longlong]
    lib.jumpy_getindex.restype = c_void_p
    lib.jumpy_vcat.argtypes = [c_void_p, p_void_p, c_longlong]
    lib.jumpy_vcat.restype = c_void_p
    lib.jumpy_array.argtypes = [c_void_p, c_int, c_void_p, c_longlong, c_longlong, c_longlong]
    lib.jumpy_array.restype = c_void_p
    lib.jumpy_nonlinear.argtypes = [c_void_p, ctypes.c_char_p, p_void_p, c_longlong]
    lib.jumpy_nonlinear.restype = c_void_p

    _LIB = lib
    return lib


# The index of jumpy_getindex marking a scalar index: its `last` entry.
_SCALAR_INDEX = -(2**63)


def _array_data(values):
    """The column-major data of a vector, or of a matrix given by rows, its
    numbers of rows and columns, its number of dimensions, and whether its
    elements are all integers."""
    if hasattr(values, "tolist"):  # NumPy arrays
        values = values.tolist()
    rows = list(values)
    if rows and all(isinstance(row, (list, tuple)) for row in rows):
        columns = len(rows[0])
        if any(len(row) != columns for row in rows):
            raise ValueError("The rows of a data matrix must have the same length")
        data = [row[j] for j in range(columns) for row in rows]
        shape = (len(rows), columns, 2)
    else:
        data = rows
        shape = (len(rows), 1, 1)
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in data):
        raise TypeError("Data arrays contain numbers")
    return data, shape, all(isinstance(x, int) for x in data)


class JuliacOps:
    """
    The compiled-library implementation of the JuMP operations. Each method is one
    C call into the entry point wrapping the same Julia function the
    juliacall ops call.
    """

    def __init__(self, lib, MOI):
        # MOI: the facade's MathOptInterface sets, constructed in this `lib`.
        self.MOI = MOI
        self._lib = lib
        self._m = lib.jumpy_new_model()
        if not self._m:  # NULL
            raise RuntimeError("Failed to create model")

    def free(self):
        if self._m:
            self._lib.jumpy_free_model(self._m)
            self._m = None

    def _node(self, node):
        if not node:  # NULL
            raise RuntimeError("Failed to build Julia expression")
        return node

    # -- Native Julia objects -------------------------------------------------

    def constant(self, value):
        if isinstance(value, int):
            if not -(2**63) <= value < 2**63:
                raise OverflowError("Integer literals must fit in a Julia Int64")
            return self._node(self._lib.jumpy_integer_constant(self._m, value))
        return self._node(self._lib.jumpy_constant(self._m, value))

    def apply(self, op, args):
        argv = (ctypes.c_void_p * len(args))(*args)
        return self._node(
            self._lib.jumpy_apply(self._m, op.encode(), argv, len(args))
        )

    def iterator(self, values):
        if all(isinstance(value, int) for value in values):
            if any(not -(2**63) <= value < 2**63 for value in values):
                raise OverflowError("Integer iterator values must fit in a Julia Int64")
            data = (ctypes.c_longlong * len(values))(*values)
            return self._node(self._lib.jumpy_integer_iterator(self._m, data, len(values)))
        data = (ctypes.c_double * len(values))(*values)
        return self._node(self._lib.jumpy_iterator(self._m, data, len(values)))

    def float_array(self, values):
        data = (ctypes.c_double * len(values))(*values)
        return self._node(self._lib.jumpy_float_array(self._m, data, len(values)))

    def array(self, values):
        data, (rows, columns, ndims), integer = _array_data(values)
        element = ctypes.c_longlong if integer else ctypes.c_double
        buffer = (element * len(data))(*data)
        return self._node(
            self._lib.jumpy_array(self._m, int(integer), buffer, rows, columns, ndims)
        )

    def getindex(self, array, indices):
        # 1-based (first, last) pairs; last is None for a scalar index.
        first = (ctypes.c_longlong * len(indices))(*(f for f, _ in indices))
        last = (ctypes.c_longlong * len(indices))(
            *(_SCALAR_INDEX if l is None else l for _, l in indices)
        )
        return self._node(
            self._lib.jumpy_getindex(self._m, array, first, last, len(indices))
        )

    def vcat(self, args):
        argv = (ctypes.c_void_p * len(args))(*args)
        return self._node(self._lib.jumpy_vcat(self._m, argv, len(args)))

    def nonlinear(self, head, args):
        argv = (ctypes.c_void_p * len(args))(*args)
        return self._node(
            self._lib.jumpy_nonlinear(self._m, head.encode(), argv, len(args))
        )

    # -- Model building ----------------------------------------------------------

    def add_variables(self, count):
        return self._node(self._lib.jumpy_variables(self._m, count))

    def constrained_variables(self, shape, set_):
        dims = (ctypes.c_longlong * len(shape))(*shape)
        return self._node(
            self._lib.jumpy_constrained_variables(
                self._m, dims, len(shape), self._set_handle(set_)
            )
        )

    def add_variable_constraints(self, variables, set_):
        if self._lib.jumpy_add_variable_constraints(
            self._m, variables, self._set_handle(set_)
        ) != 0:
            raise RuntimeError("Failed to add variable bounds or integrality")

    def _set_handle(self, set_):
        from jumpy._registry import NativeSet

        if not isinstance(set_, NativeSet) or set_._lib is not self._lib:
            raise TypeError(f"Expected an MOI set created by jumpy.{self.MOI._backend}")
        return set_.handle

    def add_constraint(self, func, set_):
        constraint = self._lib.jumpy_add_constraint(self._m, func, self._set_handle(set_))
        if not constraint:
            raise RuntimeError("Failed to add constraint")
        return constraint

    def set_objective(self, sense, func):
        if self._lib.jumpy_set_objective_sense(self._m, 0 if sense == "min" else 1) != 0:
            raise RuntimeError("Failed to set objective sense")
        if self._lib.jumpy_set_objective_function(self._m, func) != 0:
            raise RuntimeError("Failed to set objective function")

    def optimize(self):
        status = self._lib.jumpy_optimize(self._m)
        if status < 0:
            raise RuntimeError("Failed to optimize model")
        return status

    def _model_file(self, symbol, filename, action):
        import os

        entrypoint = getattr(self._lib, symbol, None)
        if entrypoint is None:
            raise RuntimeError(f"The compiled backend does not support {action}")
        path = os.fsencode(filename)
        if b"\0" in path:
            raise ValueError("The filename contains a null byte")
        entrypoint.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        entrypoint.restype = ctypes.c_int
        if entrypoint(self._m, path) != 0:
            raise RuntimeError(f"Failed to {action} {os.fsdecode(path)!r}")

    def num_variables(self):
        count = self._lib.jumpy_num_variables(self._m)
        if count < 0:
            raise RuntimeError("Failed to query variable count")
        return count

    def write_mof(self, filename):
        self._model_file("jumpy_write_mof", filename, "export model to")

    def termination_status(self):
        status = self._lib.jumpy_termination_status(self._m)
        if status < 0:
            raise RuntimeError("Failed to query termination status")
        return status

    def _solution_flag(self, name):
        result = getattr(self._lib, name)(self._m)
        if result not in (0, 1):
            raise RuntimeError("Failed to query solution availability")
        return bool(result)

    def has_values(self):
        return self._solution_flag("jumpy_has_values")

    def has_duals(self):
        return self._solution_flag("jumpy_has_duals")

    def objective_value(self):
        value = self._lib.jumpy_objective_value(self._m)
        if math.isnan(value):
            raise RuntimeError("Failed to query objective value")
        return value

    def set_attribute(self, name, value):
        setter, _ = next(s for t, s in _ATTRIBUTE_SETTERS.items() if isinstance(value, t))
        if isinstance(value, str):
            value = value.encode()
        if getattr(self._lib, setter)(self._m, name.encode(), value) != 0:
            raise RuntimeError(f"Failed to set optimizer attribute {name!r}")

    def set_time_limit_sec(self, seconds):
        if self._lib.jumpy_set_time_limit_sec(
            self._m, math.nan if seconds is None else seconds
        ) != 0:
            raise RuntimeError("Failed to set time limit")

    def dual(self, constraint):
        value = self._lib.jumpy_dual(self._m, constraint)
        if math.isnan(value):
            raise RuntimeError("Failed to query scalar constraint dual")
        return value

    def value(self, func):
        value = self._lib.jumpy_value(self._m, func)
        if math.isnan(value):
            raise RuntimeError("Failed to query value")
        return value
