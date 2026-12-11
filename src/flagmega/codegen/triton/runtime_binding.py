# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind bufferized function storage to stable Triton pointer arguments."""

from __future__ import annotations

from copy import deepcopy
import keyword
import re

from flagmega.codegen.triton.call_abi import describe_function_call_abi
from flagmega.codegen.triton.dimension_expression import emit_dimension, emit_logical
from flagmega.ir.logical_expr import LogicalExpr
from flagmega.ir.dim_expr import Dimension
from flagmega.errors import CodegenError
from flagmega.ir import IRModule, verify_buffer_plan
from flagmega.codegen.triton.pool_abi import (
    block_scope_stride,
    is_runtime_pool_space,
    memory_scope_count,
)
from flagmega.ir.distributed_storage import DistributedBufferStorageKind
from flagmega.ir.distributed_type import launch_chip_count


FUNCTION_RUNTIME_BINDING_SCHEMA = "flagmega.function-runtime-binding/v1"
DEVICE_CONTEXT_ABI = "runtime-handles/v2"
DEVICE_CONTEXT_HANDLES = ("device_mem_ptr", "device_comm_ptr")
DEVICE_CONTEXT_MODE = "device_context_mode"
DEVICE_CONTEXT_ARGUMENTS = (*DEVICE_CONTEXT_HANDLES, DEVICE_CONTEXT_MODE)


def describe_function_runtime_binding(
    module: IRModule,
    *,
    function_name: str | None = None,
    call_abi: dict[str, object] | None = None,
) -> dict[str, object]:
    """Attach every call buffer to an external or pooled pointer root.

    The result is independent of model roles.  External function values become
    explicit pointer arguments, readonly data uses its module pool, and
    SAT-allocated temporaries use target-declared function-relative pools.
    Views and aliases resolve by physical-buffer identity, not SSA spelling.
    """

    plan = verify_buffer_plan(module)
    name = module.entry if function_name is None else str(function_name)
    call_abi = deepcopy(
        describe_function_call_abi(module, function_name=name)
        if call_abi is None
        else call_abi
    )
    try:
        function_plan = plan.function_map[name]
    except KeyError as error:
        raise CodegenError(
            f"Cannot bind runtime arguments for unknown function {name!r}."
        ) from error

    argument_by_physical: dict[str, str] = {}
    arguments: list[dict[str, object]] = []
    value_bindings: list[dict[str, object]] = []
    # Final names come from one package-wide allocation, because the C++
    # backend keys argument types by name across every function.
    argument_names, pool_names = _package_argument_names(plan, module)
    final_names = argument_names[name]

    def add_external(
        value: str,
        buffer_ids: tuple[str, ...],
        role: str,
    ) -> None:
        for index, buffer_id in enumerate(buffer_ids):
            buffer = plan.buffer_map[buffer_id]
            if _is_runtime_pool_storage(plan, buffer.storage):
                value_bindings.append({
                    "role": role,
                    "value": value,
                    "buffer": buffer_id,
                    "storage": buffer.storage,
                    "runtime_argument": None,
                })
                continue
            existing = argument_by_physical.get(buffer.physical_id)
            if existing is not None:
                value_bindings.append({
                    "role": role,
                    "value": value,
                    "buffer": buffer_id,
                    "storage": buffer.storage,
                    "runtime_argument": existing,
                    "alias": True,
                })
                continue
            suffix = buffer.field or (str(index) if len(buffer_ids) > 1 else "")
            argument = final_names[(role, value, index)]
            argument_by_physical[buffer.physical_id] = argument
            arguments.append({
                "name":
                argument,
                "role":
                role,
                "value":
                value,
                "buffer":
                buffer_id,
                **({"runtime_value_kind": "scalar",
                    "scalar_dtype": buffer.dtype.value} if buffer.storage == "scalar" else {}),
            })
            value_bindings.append({
                "role": role,
                "value": value,
                "buffer": buffer_id,
                "storage": buffer.storage,
                "runtime_argument": argument,
                "alias": False,
            })

    for value, buffer_ids in function_plan.parameters:
        add_external(value, buffer_ids, "parameter")
    for value, buffer_ids in function_plan.outputs:
        add_external(value, buffer_ids, "result")

    used_storages = {
        str(value["storage"])
        for value in value_bindings
        if _is_runtime_pool_storage(plan, str(value["storage"]))
    }
    for call in call_abi["kernel_calls"]:
        for parameter in (
            *call["inputs"],
            *call["outputs"],
            *call["workspaces"],
        ):
            for binding in parameter["buffers"]:
                used_storages.add(str(binding["abi"]["storage"]))
    for binding in call_abi.get('loop_buffers', {}).values():
        used_storages.add(str(binding['abi']['storage']))

    for event in call_abi["events"]:
        if event["kind"] != "function_call":
            continue
        for edge in (*event["arguments"], *event["results"]):
            used_storages.add(str(edge["actual_abi"]["storage"]))
        used_storages.update(
            str(frame["memory_space"])
            for frame in event["memory_pools"]
        )
        # A callee may read module-scope storage this function never names in
        # an argument edge, such as readonly data reached through a parameter
        # bank. The pool must still be forwarded, so take the transitive
        # closure of what the callees actually touch.
        used_storages.update(_callee_pool_storages(plan, str(event["callee"])))

    pools: list[dict[str, object]] = []
    ordered_spaces = sorted(
        enumerate(plan.memory_spaces),
        key=lambda value: (
            0 if value[1].allocation_scope.value == "module" else 1,
            value[0],
        ),
    )
    for _, space in ordered_spaces:
        storage = space.name
        if storage not in used_storages or not _is_runtime_pool_storage(plan, storage):
            continue
        bank_root = plan.expert_bank.roots.get(storage) if plan.expert_bank is not None else None
        scope_nbytes = (
            plan.rdata_bytes
            if storage == "rdata"
            else plan.function_memory_space_bytes(name, storage)
        )
        physical_scope_count = memory_scope_count(module, space.sharing_scope)
        if storage != "rdata" and physical_scope_count != 1 and name == module.entry:
            scope_nbytes = block_scope_stride(module, space.sharing_scope, scope_nbytes)
        scope_count = physical_scope_count if name == module.entry else 1
        pool_name = pool_names[storage]
        pool = {
            "name": pool_name,
            "storage": storage,
            "nbytes": scope_nbytes * scope_count,
        }
        if bank_root is not None:
            pool["expert_bank"] = bank_root.to_data()
        if storage == "rdata":
            chip_sharded = any(
                buffer.storage == "rdata"
                and buffer.distributed_storage_kind
                is DistributedBufferStorageKind.COMPACT_PER_CHIP
                for buffer in plan.buffers
            )
            pool["chip_sharded"] = chip_sharded
            pool["chip_count"] = launch_chip_count(module) if chip_sharded else 1
            pool["segment_nbytes"] = scope_nbytes
        if physical_scope_count != 1:
            pool.update({
                "scope": space.sharing_scope.value,
                "scope_nbytes": scope_nbytes,
                "scope_count": scope_count,
                # This is an ABI strategy, not a generated-source variable.
                # Codegen lowers it through a noinline scope-base helper so the
                # physical program id cannot become a common SSA root for all
                # logical shard coordinates in a large inlined call graph.
                "scope_index": "program_id_x",
                "scope_local": name != module.entry,
            })
        pools.append(pool)
    pool_by_storage = {
        str(value["storage"]): str(value["name"]) for value in pools
    }
    for value in value_bindings:
        if value["runtime_argument"] is None:
            value["runtime_argument"] = pool_by_storage[str(value["storage"])]
            value["alias"] = True

    for call in call_abi["kernel_calls"]:
        for parameter in (
            *call["inputs"],
            *call["outputs"],
            *call["workspaces"],
        ):
            for binding in parameter["buffers"]:
                if name != module.entry:
                    _make_pool_abi_scope_local(plan, binding["abi"])
                abi = binding["abi"]
                argument, value_kind = _resolve_runtime_root(
                    module,
                    plan,
                    abi,
                    str(binding["actual"]),
                    pool_by_storage,
                    argument_by_physical,
                )
                if argument is None:
                    raise CodegenError(
                        f"Function @{name} call {call['call']!r} buffer "
                        f"{binding['actual']!r} has no runtime storage root."
                    )
                binding["runtime_argument"] = argument
                binding["runtime_value_kind"] = value_kind
                address_arguments = _bind_view_offset(module, plan, abi, pool_by_storage, argument_by_physical)
                if address_arguments:
                    binding["address_arguments"] = address_arguments

    for binding in call_abi.get('loop_buffers', {}).values():
        abi = binding['abi']
        if name != module.entry:
            _make_pool_abi_scope_local(plan, abi)
        argument, value_kind = _resolve_runtime_root(module, plan, abi, binding['actual'], pool_by_storage, argument_by_physical)
        if argument is None:
            raise CodegenError(f"Loop buffer {binding['actual']!r} has no runtime storage root.")
        binding['runtime_argument'] = argument
        binding['runtime_value_kind'] = value_kind
        _bind_view_offset(module, plan, abi, pool_by_storage, argument_by_physical)

    for event in call_abi["events"]:
        if event["kind"] != "function_call":
            continue
        for edge in (*event["arguments"], *event["results"]):
            if name != module.entry:
                _make_pool_abi_scope_local(plan, edge["actual_abi"])
                _make_pool_abi_scope_local(plan, edge["formal_abi"])
            actual_abi = edge["actual_abi"]
            argument, value_kind = _resolve_runtime_root(
                module,
                plan,
                actual_abi,
                str(edge["actual"]),
                pool_by_storage,
                argument_by_physical,
            )
            if argument is None:
                raise CodegenError(
                    f"Function @{name} nested call {event['call']!r} actual "
                    f"buffer {edge['actual']!r} has no runtime storage root."
                )
            edge["actual_runtime_argument"] = argument
            edge["actual_runtime_value_kind"] = value_kind
            _bind_view_offset(module, plan, actual_abi, pool_by_storage, argument_by_physical)
        for frame in event["memory_pools"]:
            frame["runtime_argument"] = pool_by_storage[
                str(frame["memory_space"])
            ]

    return {
        "schema": FUNCTION_RUNTIME_BINDING_SCHEMA,
        "function": name,
        "arguments": arguments,
        "values": value_bindings,
        "pools": pools,
        "signature": [
            value["name"]
            for value in (*arguments, *pools)
        ],
        "call_abi": call_abi,
    }


def _make_pool_abi_scope_local(plan, abi: dict[str, object]) -> None:
    space = plan.memory_space_map.get(str(abi.get("memory_space", "")))
    if space is None or space.sharing_scope.value != "block":
        return
    abi.pop("pool_scope_stride_bytes", None)
    abi.pop("pool_scope_index", None)
    abi["pool_scope_count"] = 1
    abi["pool_scope_local"] = True


def _bind_view_offset(module, plan, abi, pools, arguments):
    encoded = abi.get("view_byte_offset")
    if encoded is None:
        return ()
    expressions = {}
    dependencies = []
    for symbol, buffer_id in abi.get("offset_bindings", {}).items():
        buffer = plan.buffer_map[buffer_id]
        if buffer.storage != "scalar":
            raise CodegenError("A view offset must reference scalar SSA storage.")
        argument, kind = _resolve_runtime_root(module, plan,
                                               {"storage": buffer.storage, "physical_buffer": buffer.physical_id},
                                               buffer_id, pools, arguments)
        if argument is None:
            raise CodegenError(f"View offset {symbol!r} has no runtime scalar binding.")
        # Promote before multiplication: a valid byte span can exceed int32
        # even when its runtime index and shape extents fit in int32.
        expressions[symbol] = (f"tl.full((), {argument}, tl.int64)"
                               if kind == "immediate" else f"({argument}).to(tl.int64)")
        if kind != "immediate" and argument not in dependencies:
            dependencies.append(argument)
    abi["view_byte_offset_expression"] = emit_dimension(Dimension.from_data(encoded), symbols=expressions)
    return tuple(dependencies)


def _is_runtime_pool_storage(plan, storage: str) -> bool:
    space = plan.memory_space_map.get(storage)
    return bool(
        space is not None
        and is_runtime_pool_space(space)
    )


def _resolve_runtime_root(
    module: IRModule,
    plan,
    abi: dict[str, object],
    buffer_id: str,
    pool_by_storage: dict[str, str],
    argument_by_physical: dict[str, str],
) -> tuple[str | None, str]:
    storage = str(abi["storage"])
    if storage in pool_by_storage:
        return pool_by_storage[storage], "pointer"
    argument = argument_by_physical.get(str(abi["physical_buffer"]))
    if argument is not None:
        return argument, "pointer" if storage != "scalar" else "scalar"
    if storage == "scalar":
        return _scalar_immediate(module, plan, buffer_id), "immediate"
    return None, "pointer"


def _scalar_immediate(module: IRModule, plan, buffer_id: str) -> str:
    seen: set[str] = set()
    current = buffer_id
    while current not in seen:
        seen.add(current)
        try:
            buffer = plan.buffer_map[current]
        except KeyError as error:
            raise CodegenError(
                f"Scalar runtime binding references unknown buffer {current!r}."
            ) from error
        node = module.node_map.get(str(buffer.source_node or current))
        if node is not None and node.op in {
            "builtin.scalar_const",
            "tir.scalar_const",
        }:
            return repr(node.attrs["value"])
        loop_variable = _loop_induction_variable(module, str(buffer.source_node or current))
        if loop_variable is not None:
            # A loop's induction value is live only inside the loop, where the
            # generated source binds it as the loop variable.
            return loop_variable
        if node is not None and node.op == "shapes.dim_as_tensor":
            # A dimension/logical expression is emitted in place; its symbols
            # are the enclosing loop variables, which the loop source binds.
            expression = node.attrs["expression"]
            # A scalar immediate has no owning function recorded, so find
            # the loop body that contains this node instead.
            symbols = _dimension_symbols(
                module, expression, _owning_region(module, node.id))
            if isinstance(expression, LogicalExpr):
                return emit_logical(expression, symbols=symbols)
            return emit_dimension(expression, symbols=symbols)
        if buffer.alias_of is None:
            break
        current = buffer.alias_of
    raise CodegenError(
        f"Scalar buffer {buffer_id!r} is neither a function argument nor a "
        "compile-time scalar constant."
    )


# Names every generated function body or module already binds. Runtime
# arguments become the parameters of the entry and call functions, so an
# argument spelled like one of these would rebind or shadow it: the mesh
# coordinates the shared prologue assigns in every Triton and C++ function,
# the modules Triton sources import, and the C++ templates' ftt_ locals.
# Argument names are lowercase, so uppercase module constants cannot collide,
# and leading underscores are stripped, so _flagmega_ locals cannot either.
# tests/codegen/triton/test_reserved_argument_names.py checks this set
# against the prologue and import templates.
_GENERATED_CODE_NAMES = frozenset({
    "shard_x", "shard_y", "shard_index", "block_index",
    "triton", "tl", "tle", "gpu", "sme", "libdevice",
    # Helpers the IQ4/Q8 kernel templates import into the generated module.
    "accumulate_prefetched_group", "batch_partial_store", "batch_typed_reduce", "column_layout", "packets",
    "packets_cached_tables", "q8_quantize_lanes", "router_row_k256", "transport_t3", "typed_reduce",
    "vector_group",
})
# The same names are parameters of generated C++ functions, where a C++
# keyword or alternative token is not a valid parameter name.
_CPP_KEYWORDS = frozenset({
    "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor", "bool", "break", "case", "catch",
    "char", "char8_t", "char16_t", "char32_t", "class", "compl", "concept", "const", "consteval", "constexpr",
    "constinit", "const_cast", "continue", "co_await", "co_return", "co_yield", "decltype", "default", "delete",
    "do", "double", "dynamic_cast", "else", "enum", "explicit", "export", "extern", "false", "float", "for",
    "friend", "goto", "if", "inline", "int", "long", "mutable", "namespace", "new", "noexcept", "not", "not_eq",
    "nullptr", "operator", "or", "or_eq", "private", "protected", "public", "register", "reinterpret_cast",
    "requires", "return", "short", "signed", "sizeof", "static", "static_assert", "static_cast", "struct",
    "switch", "template", "this", "thread_local", "throw", "true", "try", "typedef", "typeid", "typename",
    "union", "unsigned", "using", "virtual", "void", "volatile", "wchar_t", "while", "xor", "xor_eq",
})
_RESERVED_ARGUMENT_NAMES = _GENERATED_CODE_NAMES | _CPP_KEYWORDS
_RESERVED_ARGUMENT_PATTERN = re.compile(r"shard_coord[0-9]+|ftt_[a-z0-9_]*")


def _reserved_argument_name(value: str) -> bool:
    return value in _RESERVED_ARGUMENT_NAMES or _RESERVED_ARGUMENT_PATTERN.fullmatch(value) is not None


def _argument_stem(value: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9_]+", "_", value).strip("_").lower()
    return stem or "argument"


def _moved_stem(stem: str, generated: frozenset[str] = frozenset()) -> str | None:
    """The spelling a name must move to when generated code binds or forbids it."""
    if stem[0].isdigit() or keyword.iskeyword(stem) or _reserved_argument_name(stem) or stem in generated:
        return f"argument_{stem}"
    return None


def _external_argument_candidates(
    plan, function_name: str
) -> list[tuple[tuple[str, str, int], str, tuple[str, str]]]:
    """Each buffer of a function that gets its own runtime argument, with the spelling it asks for.

    The third element is the buffer's element type and storage, which is what
    decides the C++ parameter type: two arguments may share a name only if it
    matches.

    Pool storage has no argument of its own and a buffer aliasing an earlier
    one shares that one's argument, so neither appears here.
    """
    function_plan = plan.function_map[function_name]
    seen_physical: set[str] = set()
    candidates: list[tuple[tuple[str, str, int], str, tuple[str, str]]] = []
    for role, entries in (("parameter", function_plan.parameters), ("result", function_plan.outputs)):
        for value, buffer_ids in entries:
            for index, buffer_id in enumerate(buffer_ids):
                buffer = plan.buffer_map[buffer_id]
                if _is_runtime_pool_storage(plan, buffer.storage) or buffer.physical_id in seen_physical:
                    continue
                seen_physical.add(buffer.physical_id)
                suffix = buffer.field or (str(index) if len(buffer_ids) > 1 else "")
                candidates.append((
                    (role, value, index),
                    _argument_stem("_".join(p for p in (value, suffix) if p)),
                    (str(buffer.dtype.value), str(buffer.storage)),
                ))
    return candidates


def _package_argument_names(
    plan,
    module: IRModule,
) -> tuple[dict[str, dict[tuple[str, str, int], str]], dict[str, str]]:
    """Assign every function's runtime-argument and pool names in one pass.

    The C++ backend keeps one parameter type per argument name across the whole
    package, so a name an argument is moved to -- by the reserved-name prefix or
    by a collision suffix -- has to be unique package-wide, not just within its
    own function. A name that needs no move keeps its spelling, and several
    functions may share it. Names that move are assigned afterwards, so they
    can only land on a name nothing else uses.

    A runtime pool is an argument too, and its type (a byte pointer) differs
    from an external's, so each pool storage gets one package-wide name. That
    name is the storage's own: kernel templates, the paged-attention mesh
    validator and the IQ4 call-graph entry read the pool as `workspace` or
    `rdata` literally. An external spelled like a pool storage therefore moves
    out of its way, as `tl` does, rather than pushing the pool to a suffix.
    """
    taken = {"device_dptr", *DEVICE_CONTEXT_ARGUMENTS}
    pool_stems = frozenset(
        _argument_stem(storage) for storage in plan.memory_space_map if _is_runtime_pool_storage(plan, storage))
    # A `control.for` emits its induction variable as the local `<node id>_iv`.
    # An argument spelled the same would be shadowed by it, so the call would
    # pass the integer instead of the tensor. Only a colliding spelling moves.
    loop_locals = frozenset(
        _argument_stem(f"{node.id}_iv") for node in module.nodes if node.op == "control.for")
    generated = pool_stems | loop_locals
    names: dict[str, dict[tuple[str, str, int], str]] = {}
    pending: list[tuple[str, tuple[str, str, int], str]] = []
    # What each kept spelling stands for. Functions share a spelling only when
    # it stands for the same element type and storage; a name that differs only
    # in case (`x` and `X`) lowercases to the same spelling at another type.
    owner: dict[str, tuple[str, str]] = {}
    for function_name in plan.function_map:
        kept = names[function_name] = {}
        used: set[str] = set()
        for key, stem, signature in _external_argument_candidates(plan, function_name):
            if (_moved_stem(stem, generated) is None and stem not in used
                    and stem not in {"device_dptr", *DEVICE_CONTEXT_ARGUMENTS}
                    and owner.setdefault(stem, signature) == signature):
                kept[key] = stem
                used.add(stem)
                taken.add(stem)
            else:
                pending.append((function_name, key, stem))
    for function_name, key, stem in pending:
        base = _moved_stem(stem, generated) or stem
        result, ordinal = base, 1
        while result in taken:
            result = f"{base}_{ordinal}"
            ordinal += 1
        taken.add(result)
        names[function_name][key] = result
    pools: dict[str, str] = {}
    for storage in sorted(plan.memory_space_map):
        if not _is_runtime_pool_storage(plan, storage):
            continue
        base = _argument_stem(storage)
        base = _moved_stem(base) or base
        result, ordinal = base, 1
        while result in taken:
            result = f"{base}_{ordinal}"
            ordinal += 1
        taken.add(result)
        pools[storage] = result
    return names, pools


__all__ = [
    "FUNCTION_RUNTIME_BINDING_SCHEMA",
    "describe_function_runtime_binding",
]


def _loop_induction_variable(module: IRModule, value_id: str) -> str | None:
    """Return the loop variable name when a value is a body's induction formal."""
    for node in module.nodes:
        if node.op != "control.for":
            continue
        region = module.function_map.get(str(node.attrs.get("callee", "")))
        if region is not None and region.parameters and region.parameters[0] == value_id:
            return f"{node.id}_iv"
    return None


def _callee_pool_storages(plan, name: str, seen: frozenset[str] = frozenset()) -> set[str]:
    """Return every runtime pool storage a callee and its callees touch."""
    if name in seen:
        return set()
    function_plan = plan.function_map.get(name)
    if function_plan is None:
        return set()
    seen = seen | {name}
    result: set[str] = set()
    for value, ids in (
        *function_plan.parameters,
        *function_plan.outputs,
        *function_plan.values,
    ):
        for buffer_id in ids:
            buffer = plan.buffer_map.get(buffer_id)
            if buffer is not None and _is_runtime_pool_storage(plan, buffer.storage):
                result.add(str(buffer.storage))
    for call in function_plan.calls:
        result.update(_callee_pool_storages(plan, call.callee, seen))
    return result


def _dimension_symbols(module, expression, function_name=None) -> dict[str, str]:
    """Bind a dimension expression's symbols to generated source names.

    The symbol names a loop's induction value. Inside the loop body that value
    arrives as the body's own induction formal, so bind the symbol to that
    parameter rather than to the caller's loop variable, which is not in
    scope there.
    """
    from flagmega.ir.dim_expr import DimVar
    from flagmega.ir.logical_expr import DimCompare, LogicalNot

    names: dict[str, str] = {}

    def visit(value) -> None:
        if isinstance(value, DimVar):
            names[value.symbol] = value.symbol
            return
        for operand in (
            *getattr(value, "operands", ()),
            *((value.lhs, value.rhs) if isinstance(value, DimCompare) else ()),
            *((value.operand,) if isinstance(value, LogicalNot) else ()),
        ):
            visit(operand)

    visit(expression)
    local = _local_induction_formal(module, function_name)
    if local is not None:
        return {symbol: local for symbol in names}
    return names


def _owning_region(module, node_id):
    """Return the loop-body function whose closure contains this node."""
    from flagmega.passes.functions.graph import function_nodes
    from flagmega.ir.region import is_region

    for function in module.functions:
        if not is_region(function):
            continue
        if any(value.id == node_id for value in function_nodes(module, function)):
            return function.name
    return None


def _local_induction_formal(module, function_name):
    """Return this function's induction formal when it is a loop body."""
    if function_name is None:
        return None
    for node in module.nodes:
        if node.op != "control.for" or str(node.attrs.get("callee", "")) != function_name:
            continue
        region = module.function_map.get(function_name)
        if region is not None and region.parameters:
            return region.parameters[0]
    return None
