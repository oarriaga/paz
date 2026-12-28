import os
import re
import sys
import pickle
import inspect
import hashlib
import tempfile
import warnings
import functools
import importlib.metadata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax

CACHE_DIR = "~/.cache/paz/programs"


def cache(function, cache_dir=CACHE_DIR, static_argnums=(), static_argnames=(), key=""):  # fmt: skip
    """Jits `function` and keeps its exported program on disk.

    The first call for an argument signature loads the program from
    `cache_dir`, or traces `function` and writes the program there. A
    program is reused only when the source of the function's package (or
    script directory), of paz and of the local packages its module imports,
    the versions of the installed packages it imports, the Python, jax,
    jaxlib, optax and keras versions, the platform, the x64 and PRNG flags,
    the argument shapes, dtypes and pytree structure, the static values and
    `key` all match. Files named `*_test.py` are not read.

    Args:
        function: named function, optionally already wrapped by `jax.jit`.
        cache_dir: directory of the programs.
        static_argnums: positions of arguments fixed while tracing.
        static_argnames: names of arguments fixed while tracing.
        key: describes what the cache cannot see, such as weights loaded
            while tracing, globals set at run time, constants imported
            from a local package, or a package reached only through
            another package. Required for a closure.

    Returns:
        Function with the call signature and results of `jax.jit(function)`.

    Static values must be None, bool, int, float, str, bytes or tuples of
    them. `jax.vmap` and `jax.grad` cannot be applied to the result; apply
    them inside `function`. Host callbacks (`jax.debug.print`) cannot be
    exported. Files are read with pickle: only use a trusted `cache_dir`.
    Warns when `cache_dir` holds more than 2 GiB; nothing is deleted.
    """
    plain = unwrap_jit(function)
    validate(plain, key)
    signature = inspect.signature(plain)
    static_args = (signature, static_argnums, static_argnames)
    static_names = select_static_names(*static_args)

    @functools.wraps(plain)
    def call(*args, **kwargs):
        split_args = (signature, static_names, args, kwargs)
        statics, dynamics = split_arguments(*split_args)
        leaves, tree = jax.tree.flatten(dynamics)
        types = tuple(describe_leaf(leaf) for leaf in leaves)
        program_key = (tree, types, encode_statics(statics))
        flat_args = (function, signature, tree, statics)
        flat_function = build_flat_function(*flat_args)
        name = build_name(plain, program_key, key)
        path = Path(cache_dir).expanduser() / name
        program, output_tree = load(path, flat_function, leaves)
        return jax.tree.unflatten(output_tree, program.call(*leaves))

    # jit runs call only while tracing, so repeated calls skip the disk
    return jax.jit(call, static_argnames=tuple(static_names))


def unwrap_jit(function):
    has_code = hasattr(function, "__code__")
    is_jitted = hasattr(function, "__wrapped__") and not has_code
    return function.__wrapped__ if is_jitted else function


def validate(function, key):
    if not inspect.isfunction(function):
        message = f"cache needs a named function, got {function!r}"
        raise TypeError(f"{message}; wrap it in a def")
    if function.__name__ == "<lambda>":
        raise ValueError("cache cannot tell lambdas apart; use a named def")
    if function.__closure__ and not key:
        names = ", ".join(function.__code__.co_freevars)
        message = f"{function.__qualname__} captures {names}"
        advice = "pass them as arguments or describe them in key"
        raise ValueError(f"{message}; {advice}")


def select_static_names(signature, static_argnums, static_argnames):
    names = list(signature.parameters)
    positional = [names[index] for index in static_argnums]
    return frozenset(positional) | frozenset(static_argnames)


def split_arguments(signature, static_names, args, kwargs):
    arguments = signature.bind(*args, **kwargs).arguments
    statics, dynamics = {}, {}
    for name, value in arguments.items():
        if name in static_names:
            statics[name] = value
        else:
            dynamics[name] = value
    return statics, dynamics


def describe_leaf(leaf):
    return (leaf.shape, leaf.dtype, leaf.weak_type)


def encode_statics(statics):
    encoded = [(name, encode_static(value)) for name, value in statics.items()]
    return tuple(sorted(encoded))


def encode_static(value):
    # exact types: numpy scalars subclass float but print without their dtype
    if type(value) in (type(None), bool, int, float, str, bytes):
        encoded = f"{type(value).__name__}:{value!r}"
    elif isinstance(value, tuple):
        items = ",".join(encode_static(item) for item in value)
        encoded = f"{type(value).__qualname__}({items})"
    else:
        allowed = "None, bool, int, float, str, bytes or tuples of them"
        raise TypeError(f"static value {value!r} is not one of {allowed}")
    return encoded


def build_flat_function(function, signature, tree, statics):
    def flat_function(*leaves):
        arguments = {**jax.tree.unflatten(tree, leaves), **statics}
        names = [name for name in signature.parameters if name in arguments]
        bound = signature.bind_partial()
        bound.arguments.update((name, arguments[name]) for name in names)
        return function(*bound.args, **bound.kwargs)

    return flat_function


def build_name(function, program_key, key):
    tree, types, encoded = program_key
    code = function.__code__
    # scripts in one directory are all __main__; the file name separates them
    identity = [Path(code.co_filename).name, str(code.co_firstlineno)]
    parts = [hash_code(function.__module__), *identity, key, str(tree)]
    parts.extend(str(leaf_type) for leaf_type in types)
    parts.extend([repr(encoded), jax.export.default_export_platform()])
    parts.extend(describe_flags())
    digest = hashlib.sha256("\n".join(parts).encode()).hexdigest()[:24]
    name = f"{function.__module__}.{function.__qualname__}"
    return f"{re.sub(r'[^A-Za-z0-9_.]', '_', name)}-{digest}.program"


@functools.lru_cache
def hash_code(module_name):
    digest = hashlib.sha256(describe_environment().encode())
    for name in sorted({module_name.partition(".")[0], "paz"}):
        digest.update(f"\0{name}\0{hash_sources(name)}".encode())
    # the function's own file counts even when it is a test file
    digest.update(Path(sys.modules[module_name].__file__).read_bytes())
    for name in find_packages(module_name):
        digest.update(f"\0{name}\0{describe_package(name)}".encode())
    return digest.hexdigest()


@functools.lru_cache
def describe_environment():
    names = ("jax", "jaxlib", "optax", "keras")
    versions = [f"{name}=={importlib.metadata.version(name)}" for name in names]
    return "\n".join([sys.version, *versions])


@functools.lru_cache
def hash_sources(name):
    root = find_root(name)
    digest = hashlib.sha256()
    for path in find_sources(name, root):
        digest.update(f"\0{path.relative_to(root)}\0".encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def find_root(name):
    top = sys.modules[name]
    if has_file(name) and hasattr(top, "__path__"):
        root = Path(list(top.__path__)[0])
    elif has_file(name):
        root = Path(top.__file__).parent
    else:
        raise ValueError(f"{name} was defined interactively, no source")
    return root


def has_file(name):
    top = sys.modules.get(name)
    has_path = bool(list(getattr(top, "__path__", [])))
    return has_path or bool(getattr(top, "__file__", ""))


def find_sources(name, root):
    is_package = hasattr(sys.modules[name], "__path__")
    paths = sorted(root.rglob("*.py") if is_package else root.glob("*.py"))
    # tests are not part of a traced program; editing one must not retrace
    return [path for path in paths if not path.name.endswith("_test.py")]


def find_packages(module_name):
    values = vars(sys.modules[module_name]).values()
    names = {find_package(value) for value in values}
    names = {name for name in names if has_file(name)}
    return sorted(names - sys.stdlib_module_names - {"builtins"})


def find_package(value):
    if inspect.ismodule(value):
        name = value.__name__
    elif inspect.isfunction(value) or inspect.isclass(value):
        name = value.__module__
    else:
        name = type(value).__module__
    return name.partition(".")[0] if isinstance(name, str) else ""


def describe_package(name):
    installed = {"site-packages", "dist-packages"}
    is_installed = not installed.isdisjoint(find_root(name).parts)
    return find_version(name) if is_installed else hash_sources(name)


def find_version(name):
    try:
        version = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        version = str(getattr(sys.modules[name], "__version__", ""))
    return version


def describe_flags():
    flags = ("jax_enable_x64", "jax_default_prng_impl")
    flags = flags + ("jax_threefry_partitionable", "jax_numpy_dtype_promotion")
    flags = flags + ("jax_default_matmul_precision",)
    return [f"{flag}={getattr(jax.config, flag)}" for flag in flags]


def load(path, flat_function, leaves):
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        content = trace(flat_function, leaves)
        write(path, content)
    return unpack(path, content)


def trace(flat_function, leaves):
    output_trees = []

    def flat_outputs(*leaves):
        outputs, output_tree = jax.tree.flatten(flat_function(*leaves))
        output_trees.append(output_tree)
        return outputs

    exported = jax.export.export(jax.jit(flat_outputs))(*leaves)
    return pickle.dumps((exported.serialize(), output_trees[0]))


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".partial")
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(content)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    warn_if_large(path.parent, 2 * 1024**3)


def warn_if_large(directory, max_bytes):
    total = sum(path.stat().st_size for path in directory.glob("*.program"))
    if total > max_bytes:
        message = f"{directory} holds {total / 1024**3:.1f} GiB of programs"
        warnings.warn(f"{message}; paz.clear_cache() deletes them")


def unpack(path, content):
    try:
        serialized, output_tree = pickle.loads(content)
        program = jax.export.deserialize(serialized)
    except Exception as error:
        message = f"cannot load {path}; delete it to trace again"
        raise RuntimeError(message) from error
    return program, output_tree


def clear_cache(cache_dir=CACHE_DIR):
    directory = Path(cache_dir).expanduser()
    for pattern in ("*.program", "*.partial"):
        for path in directory.glob(pattern):
            path.unlink(missing_ok=True)


def precompile(function, arguments, kwargs):
    """Compiles a jitted `function` for several argument sets at once.

    Args:
        function: function wrapped by `jax.jit` or `paz.cache`.
        arguments: list of tuples with the positional arguments of a call.
        kwargs: dictionary of keyword arguments shared by every call.

    Returns:
        List with one compiled program for each tuple in `arguments`.

    The programs can be called directly. In the same process, a later call
    of `function` reuses its program from JAX's in-memory cache instead of
    compiling again. For that the call needs arguments of the same shapes
    and dtypes, passed the same way: those of `kwargs` by keyword. JAX also
    writes the programs to its on-disk cache when one is configured
    (`jax_compilation_cache_dir`), under its usual size and time limits.
    """

    def compile_program(lowered):
        return lowered.compile()

    # lowering traces Python code, which holds Python's lock, so threads
    # would not speed it up; XLA releases the lock while it compiles
    lowered = [function.lower(*args, **kwargs) for args in arguments]
    # more threads than cores only add compiler memory
    num_threads = min(len(lowered), os.cpu_count() or 1)
    with ThreadPoolExecutor(max(num_threads, 1)) as pool:
        return list(pool.map(compile_program, lowered))
