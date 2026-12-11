# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Execution and binding contract for two-shard SM120 decode attention."""

import ast
from itertools import combinations

from flagmega.codegen.triton.physical_access import emit_storage_pointer
from flagmega.errors import CodegenError
from flagmega.ir.execution_mesh import ExecutionMesh

ATTENTION_HEADS = 16
CONTEXT_SHARDS = 2
HEAD_DIM = 256
ATTENTION_MESH = ExecutionMesh.fixed((CONTEXT_SHARDS, ATTENTION_HEADS), axes=("b0", "block_task"))

_PARTIAL_FIELDS = ("partial_max", "partial_sum", "partial_accumulator")


def _require(condition, detail):
    if not condition:
        raise CodegenError(f"Paged-attention head mesh {detail}.")


def _binding(call, side, formal):
    buffers = [buffer for group in call[side] if group["formal"] == formal for buffer in group["buffers"]]
    _require(len(buffers) == 1, f"requires one binding for {formal}")
    return buffers[0]


def _workspace_view(binding, dtype, lanes, count):
    abi = binding["abi"]
    itemsize = 4 if dtype == "float32" else 2
    start = abi["pool_byte_offset"]
    # The pool is identified by its storage; the argument spelling is whatever runtime binding assigned.
    _require(isinstance(binding["runtime_argument"], str) and binding["runtime_argument"]
             and abi["memory_sharing_scope"] == "chip"
             and abi["storage"] == "workspace" and not abi.get("pool_scope_stride_bytes")
             and "view_byte_offset" not in abi and abi["scalar_dtype"] == dtype
             and abi["scalar_itemsize"] == itemsize and abi["scalar_lane_count"] == lanes
             and start >= 0 and start % max(itemsize * lanes, abi["alignment_bytes"]) == 0,
             "requires a statically aligned CHIP workspace view")
    return start, start + count * itemsize


def _expression(text):
    """Evaluate the renderer's integer address and predicate expressions."""
    tree = ast.parse(text, mode="eval")
    allowed = (ast.Expression, ast.BinOp, ast.Add, ast.Mult, ast.FloorDiv, ast.Mod, ast.BitAnd,
               ast.Compare, ast.Lt, ast.Name, ast.Load, ast.Constant)
    _require(all(isinstance(node, allowed) for node in ast.walk(tree)),
             "requires static scalar address arithmetic")
    code = compile(tree, "<paged-attention-address>", "eval")

    def value(coordinates):
        try:
            return eval(code, {"__builtins__": {}}, coordinates)
        except (NameError, TypeError) as error:
            raise CodegenError("Paged-attention address uses an unverified coordinate.") from error

    return value


def _address(text, binding):
    abi = binding["abi"]
    itemsize = abi["scalar_itemsize"]
    base = emit_storage_pointer(abi, binding["runtime_argument"])
    _require(text.count(base) == 1, "must apply its typed workspace base exactly once")
    expression = _expression(text.replace(base, str(abi["pool_byte_offset"] // itemsize)))
    return lambda coordinates: expression(coordinates) * itemsize


def verify_attention_head_mesh(request, descriptor, calls, events):
    """Prove the 32 partial and two combine writers over the bound views."""
    tasks, owners, dim = ATTENTION_HEADS, CONTEXT_SHARDS, HEAD_DIM
    _require(descriptor["target_architecture"] == "sm120"
             and request["tasks_per_owner"] == tasks and tuple(request["grid"]) == (owners * tasks, 1, 1)
             and request["num_warps"] == 4 and request["program_kind"] == "persistent"
             and request.get("requires_grid_wide_sync") is True
             and tuple(request["data_placement"]["hierarchy"]) == (owners,)
             and request["data_placement"]["hierarchy_levels"] == "b"
             and [call["family"] for call in calls] == ["paged_attention_partial", "paged_attention_combine"],
             "requires a four-warp SM120 partial/combine pair")
    partial, combine = calls
    _require(len(events) == 3, "requires one full-grid barrier between its two calls")
    before, barrier, after = events
    _require(all(event["kind"] == "tir.kernel_call" and event["call"] == call["call"]
                 and event["participation_active"] == "True" and not event["barrier_before"]
                 and not call.get("internal_grid_barriers")
                 for event, call in ((before, partial), (after, combine)))
             and barrier["kind"] == "barrier" and barrier["scope"] == "grid"
             and not barrier.get("axis_group_axes") and not barrier.get("barrier_axis_group_key")
             and tuple(barrier["after"]) == (partial["call"],) and barrier["before"] == combine["call"]
             and set(barrier["hazards"]) == {"READ->WRITE", "WRITE->READ"},
             "requires a convergent barrier ordering the published partials and aliased query")
    _require(all(call["context_shards"] == owners and call["num_query_heads"] == tasks
                 and call["head_dim"] == dim for call in calls)
             and partial["variant"] == "decode_t16" and partial["token_tile"] == 16
             and partial["block_size"] == 256 and partial["num_kv_heads"] == 2
             and partial["scale"] == "0.0625" and partial["local_capacity"] == tasks
             and partial["query_lanes"] == partial["query_dim_stride"] == 8
             and partial["accumulator_dim_stride"] == 1
             and partial["probability_rounding"] == "normalized"
             and partial["softmax_block_size"] == 64 and partial["softmax_traversal"] == "forward"
             and combine["variant"] == "decode" and combine["tile"] == 128
             and combine["local_capacity"] == tasks * dim // owners,
             "requires the original traversal, reduction and combine geometry")

    query = _binding(partial, "inputs", "q")
    result = _binding(combine, "outputs", "result")
    producer = [_binding(partial, "outputs", f"result_{index}") for index in range(3)]
    consumer = [_binding(combine, "inputs", name) for name in ("max_state", "sum_state", "acc_state")]
    query_span = _workspace_view(query, "bfloat16", 8, tasks * dim)
    _require(_workspace_view(result, "bfloat16", 8, tasks * dim) == query_span,
             "requires the original in-place query overwrite")
    widths = (1, 1, dim)
    spans = []
    for written, read, width in zip(producer, consumer, widths, strict=True):
        count = owners * tasks * width
        span = _workspace_view(written, "float32", 1, count)
        _require(span == _workspace_view(read, "float32", 1, count)
                 and written["abi"]["physical_buffer"] == read["abi"]["physical_buffer"],
                 "requires each combine input to share its producer's view")
        spans.append(span)
    _require(all(a[1] <= b[0] or b[1] <= a[0] for a, b in combinations([query_span, *spans], 2)),
             "requires disjoint partials and query before the barrier")
    expected_ranges = {("write", *query_span), *(("read", *span) for span in spans)}
    barrier_ranges = {(r["mode"], r["offset"], r["offset"] + r["nbytes"])
                      for r in barrier["ranges"] if r["storage"] == "workspace"}
    _require(barrier_ranges == expected_ranges, "barrier must cover the query and every partial view")

    q_address = _address(partial["query"], query)
    output_address = _address(combine["result"], result)
    write_addresses = [_address(partial[field], binding)
                       for field, binding in zip(_PARTIAL_FIELDS, producer, strict=True)]
    read_bases = [_address(combine[field], binding)
                  for field, binding in zip(_PARTIAL_FIELDS, consumer, strict=True)]
    owner_fields = ("partial_owner", "partial_sum_owner", "partial_accumulator_owner")
    read_owners = [_expression(combine[field]) for field in owner_fields]
    read_offsets = [_expression(combine[f"{field}_offset"]) for field in _PARTIAL_FIELDS]
    read_strides = [combine[f"{field}_owner_stride"] for field in _PARTIAL_FIELDS]
    partial_active, shard, head, token = (_expression(partial[field]) for field in
                                          ("active", "context_shard", "head", "query_token"))
    combine_active, writer, combine_head, dimension, result_offset = (
        _expression(combine[field]) for field in ("active", "writer_active", "head", "dimension", "result_offset"))

    for pid in range(owners * tasks):
        s, h = divmod(pid, tasks)
        coordinates = {"shard_coord0": s, "shard_index": s, "block_index": pid,
                       "_flagmega_task_index": h, "attention_state_offsets": h}
        _require(partial_active(coordinates) and (shard(coordinates), head(coordinates), token(coordinates)) == (s, h, 0)
                 and q_address(coordinates) == query_span[0] + 2 * h * dim,
                 "partial must read the full query head at token zero")
        for address, span, width in zip(write_addresses, spans, widths, strict=True):
            _require(address(coordinates) == span[0] + 4 * pid * width,
                     "partial must write exactly its shard/head slot")
        if h != 0:
            continue
        for offset in range(combine["local_capacity"]):
            coordinates["attention_output_offsets"] = offset
            scalar = s * combine["local_capacity"] + offset
            g, d = divmod(scalar, dim)
            _require(combine_active(coordinates) and writer(coordinates)
                     and (combine_head(coordinates), dimension(coordinates)) == (g, d)
                     and output_address(coordinates) + 2 * result_offset(coordinates) == query_span[0] + 2 * scalar,
                     "combine must cover its eight original result heads")
            for part in range(owners):
                coordinates["attention_part"] = part
                for base, owner, local, stride, span, width in zip(
                        read_bases, read_owners, read_offsets, read_strides, spans, widths, strict=True):
                    address = base(coordinates) + 4 * (owner(coordinates) * stride + local(coordinates))
                    expected = span[0] + 4 * ((part * tasks + g) * width + (d if width > 1 else 0))
                    _require(address == expected, "combine read must agree with the partial writer")

    return {
        "tasks_per_owner": tasks, "owner_count": owners, "order": "owner-then-task",
        "attention_writers": {
            "partial_ctas": owners * tasks,
            "combine_ctas": list(range(0, owners * tasks, tasks)),
            "max_scalars": owners * tasks, "sum_scalars": owners * tasks,
            "accumulator_scalars": owners * tasks * dim, "result_scalars": tasks * dim,
            "workspace_byte_ranges": dict(zip(("query_result", "max", "sum", "accumulator"),
                                              map(list, (query_span, *spans)), strict=True)),
        },
    }
