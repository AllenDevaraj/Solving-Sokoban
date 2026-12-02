"""Static checks and a restricted namespace for LLM-generated reward code.

These are guard rails against accidental misuse (file access, imports,
reflection, unbounded loops), not a security boundary. Candidate training
always runs in a separate process with a wall-clock limit.

Required interface of a candidate module::

    def prepare(static: dict) -> dict:            # optional, once per episode start
        ...
    def compute_reward(prev: dict, next: dict, event: dict, static: dict, cache: dict) -> tuple[float, dict]:
        ...  # returns (reward, {component_name: float})
"""

from __future__ import annotations

import ast
import collections
import math
import time

import numpy as np

FORBIDDEN_NAMES = {
    "eval", "exec", "compile", "open", "__import__", "globals", "locals", "vars", "getattr", "setattr",
    "delattr", "input", "breakpoint", "exit", "quit", "memoryview", "type", "object", "super", "help",
    "classmethod", "staticmethod", "property", "dir", "id", "hash",
}
FORBIDDEN_NP_ATTRS = {
    "load", "save", "savez", "savez_compressed", "fromfile", "tofile", "loadtxt", "savetxt", "genfromtxt",
    "memmap", "ctypeslib", "lib", "f2py", "testing", "show_config", "DataSource", "fromregex", "frombuffer",
    "ctypes", "random",
}
SAFE_BUILTINS = {
    name: getattr(__builtins__, name) if hasattr(__builtins__, name) else __builtins__[name]
    for name in (
        "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int", "len", "list", "map", "max",
        "min", "range", "reversed", "round", "set", "sorted", "sum", "tuple", "zip", "isinstance", "frozenset",
        "pow", "divmod", "str", "TypeError", "ValueError", "KeyError", "IndexError", "ZeroDivisionError", "Exception",
    )
}


def _numpy_only_import(name, globals=None, locals=None, fromlist=(), level=0):
    """NumPy's C methods (e.g. ndarray.sum) import numpy submodules through the calling
    frame's builtins. Generated code cannot call this itself (``__import__`` and import
    statements are rejected by ``check_source``); it only lets numpy internals load."""
    if level == 0 and (name == "numpy" or name.startswith("numpy.") or name in ("math", "collections")):
        return __import__(name, globals, locals, fromlist, level)
    raise ImportError(f"import of {name!r} is not allowed")


SAFE_BUILTINS["__import__"] = _numpy_only_import


class RewardCodeError(Exception):
    pass


def check_source(src: str) -> ast.Module:
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        raise RewardCodeError(f"syntax error: {e}") from e
    funcs = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            funcs.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
            pass
        else:
            raise RewardCodeError(f"top level may only define functions and constants, found {type(node).__name__}")
    if "compute_reward" not in funcs:
        raise RewardCodeError("missing compute_reward(prev, next, event, static, cache)")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise RewardCodeError("imports are not allowed; np, math and deque are provided")
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef, ast.Await, ast.Yield,
                             ast.YieldFrom, ast.With, ast.AsyncWith)):
            raise RewardCodeError(f"{type(node).__name__} is not allowed")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise RewardCodeError(f"use of {node.id!r} is not allowed")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise RewardCodeError(f"private attribute {node.attr!r} is not allowed")
            if isinstance(node.value, ast.Name) and node.value.id == "np" and node.attr in FORBIDDEN_NP_ATTRS:
                raise RewardCodeError(f"np.{node.attr} is not allowed")
        if isinstance(node, ast.While):
            # unbounded loops are a common way for generated code to hang
            if isinstance(node.test, ast.Constant) and node.test.value:
                raise RewardCodeError("while True loops are not allowed")
    return tree


def load_candidate(src: str) -> dict:
    """Checks and executes candidate source; returns its namespace."""
    check_source(src)
    ns = {"__builtins__": SAFE_BUILTINS, "np": np, "math": math, "deque": collections.deque}
    try:
        exec(compile(src, "<reward_candidate>", "exec"), ns)  # noqa: S102 - checked above
    except Exception as e:  # noqa: BLE001
        raise RewardCodeError(f"module execution failed: {type(e).__name__}: {e}") from e
    if not callable(ns.get("compute_reward")):
        raise RewardCodeError("compute_reward is not callable")
    return ns


def check_output(out, max_abs: float = 1e3):
    if not (isinstance(out, tuple) and len(out) == 2):
        raise RewardCodeError("compute_reward must return (reward, components)")
    r, comps = out
    try:
        r = float(r)
    except Exception as e:  # noqa: BLE001
        raise RewardCodeError(f"reward is not a number: {r!r}") from e
    if not math.isfinite(r) or abs(r) > max_abs:
        raise RewardCodeError(f"reward {r} is not finite or exceeds |{max_abs}|")
    if not isinstance(comps, dict):
        raise RewardCodeError("components must be a dict")
    clean = {}
    for k, v in comps.items():
        try:
            v = float(v)
        except Exception as e:  # noqa: BLE001
            raise RewardCodeError(f"component {k!r} is not a number") from e
        if not math.isfinite(v):
            raise RewardCodeError(f"component {k!r} is not finite")
        clean[str(k)] = v
    return r, clean


class Timer:
    def __init__(self):
        self.total = 0.0
        self.calls = 0

    def __enter__(self):
        self.t = time.perf_counter()

    def __exit__(self, *a):
        self.total += time.perf_counter() - self.t
        self.calls += 1

    @property
    def mean_us(self):
        return 1e6 * self.total / max(1, self.calls)
