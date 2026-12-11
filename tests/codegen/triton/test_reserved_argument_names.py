# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""A runtime argument never takes a name the generated functions already bind.

Every entry and call function starts with the shared mesh-coordinate prologue
(shard_coord<N>, shard_x, shard_y, shard_index, block_index) and generated
Triton modules import tl, tle, triton, libdevice, ... . Runtime arguments are
named after editable IR values and become the functions' parameters, so an IR
value spelled like one of those names must get another parameter name.
"""

import ast
import re
from pathlib import Path

import pytest

from flagmega import ir as fm
from flagmega.artifacts import write_artifact
from flagmega.compiler import Compiler
from flagmega.options import CompileOptions

N, K = 256, 1024
RESERVED = ("shard_x", "shard_y", "shard_index", "shard_coord0", "shard_coord1", "block_index", "tl", "tle",
            "triton", "libdevice", "gpu", "sme", "ftt_source")
NAMES = ("value", *RESERVED)


def _add(name):

    class Graph(fm.Module):

        def forward(self):
            value = self.input(name, fm.tensor_type("float32", (K, )), id=name)
            self.function("main", (value, ), (fm.F.math.add(value, value), ))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def _fp8_projection(name):

    class Graph(fm.Module):

        def forward(self):
            value = self.input(name, fm.tensor_type("bfloat16", (1, K)), id=name)
            weight = self.input("weight", fm.tensor_type("float8_e4m3fn", (N, K)), id="weight")
            scale = self.input("weight_scale", fm.tensor_type("float32", (N // 128, K // 128)), id="weight_scale")
            output = fm.F.math.block_scaled_matmul(value, weight, scale, weight_block_n=128, weight_block_k=128,
                                                   name="projection")
            self.function("main", (value, weight, scale), (output, ))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def _artifact(tmp_path, module, target):
    lowered = Compiler(CompileOptions(target=target)).compile(module).module
    return lowered, write_artifact(lowered, tmp_path / "artifact", target=target, emit_executable=True)


def _rebound_parameters(source):
    """Parameters a function body assigns, other than AMD's ``p = pin(p)`` uniform pinning."""
    rebound = {}
    for function in ast.walk(ast.parse(source)):
        if not isinstance(function, ast.FunctionDef):
            continue
        parameters = {argument.arg for argument in function.args.args}
        names = set()
        for node in ast.walk(function):
            if isinstance(node, ast.Assign):
                pinned = (isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                          and node.value.func.id == "_flagmega_amd_uniform_parameter")
                names |= {target.id for target in node.targets if isinstance(target, ast.Name) and not pinned}
            elif isinstance(node, (ast.For, ast.AugAssign, ast.AnnAssign)) and isinstance(node.target, ast.Name):
                names.add(node.target.id)
        if names & parameters:
            rebound[function.name] = sorted(names & parameters)
    return rebound


def _parameters(source):
    return {argument.arg for function in ast.walk(ast.parse(source)) if isinstance(function, ast.FunctionDef)
            for argument in function.args.args}


@pytest.mark.parametrize("build", [_add, _fp8_projection], ids=["add", "fp8_projection"])
@pytest.mark.parametrize("target", ["nvidia-sm90", "nvidia-sm120", "amd-gfx1201"])
@pytest.mark.parametrize("name", NAMES)
def test_runtime_arguments_avoid_the_names_generated_code_binds(tmp_path, target, build, name):
    _, path = _artifact(tmp_path, build(name), target)
    source = (path / "generated_kernels.py").read_text()
    assert not _rebound_parameters(source)
    assert not set(RESERVED) & _parameters(source)


@pytest.mark.parametrize("name", NAMES)
def test_gfx1100_runtime_arguments_avoid_the_names_generated_code_binds(tmp_path, name):
    _, path = _artifact(tmp_path, _add(name), "amd-gfx1100")
    source = (path / "generated_kernels.py").read_text()
    assert not _rebound_parameters(source)
    assert not set(RESERVED) & _parameters(source)


def test_an_unreserved_name_keeps_its_spelling(tmp_path):
    # Only reserved spellings move; ordinary names stay readable and stable.
    for name in ("value", "shard", "shard_coord", "block_indices", "tl_value"):
        _, path = _artifact(tmp_path / name, _add(name), "nvidia-sm90")
        assert name in _parameters((path / "generated_kernels.py").read_text())


@pytest.mark.parametrize("name", ["shard_x", "block_index", "ftt_source", "float", "new", "this"])
def test_cpp_runtime_arguments_avoid_the_names_generated_code_binds(tmp_path, name):
    import re

    from flagmega.codegen.cpp.renderer import render_cpp_source_package

    lowered = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="cpp")).compile(_add(name)).module
    render_cpp_source_package(lowered, tmp_path)
    source = (tmp_path / "generated_kernels.cpp").read_text()
    # A parameter is "<type> *<name>" in a function signature; the prologue and
    # templates declare their own locals with these names.
    parameters = set(re.findall(r"\*\s*(\w+)\s*[,)]", source))
    assert name not in parameters and f"argument_{name}" in parameters


def _macro(path, name):
    source = path.read_text()
    start = source.index(f"{{% macro {name}(")
    return source[start:source.index("{%- endmacro %}", start)]


def _sample(template_name):
    # shard_coord{{ axis }} -> shard_coord0
    return re.sub(r"\{\{[^}]*\}\}", "0", template_name)


def test_every_prologue_local_is_reserved():
    from flagmega.codegen.triton.runtime_binding import _reserved_argument_name

    codegen = Path(__file__).parents[3] / "src" / "flagmega" / "codegen"
    triton_prologue = _macro(codegen / "triton" / "entrypoints" / "_common.py.jinja", "mesh_coordinates")
    cpp_prologue = _macro(codegen / "cpp" / "templates" / "entrypoints" / "_common.cpp.jinja", "mesh_coordinates")
    names = {_sample(name) for name in re.findall(r"^\s+([A-Za-z_][\w{}\s]*?)\s*=[^=]", triton_prologue, re.M)}
    names |= {_sample(name) for name in re.findall(r"const ftt::dim_t ([\w{}\s]+?)\s*=", cpp_prologue)}
    assert {"shard_coord0", "shard_x", "shard_y", "shard_index", "block_index"} <= names
    # Argument names are lowercase and never start with an underscore.
    unreserved = {name for name in names
                  if not name.startswith("_") and name == name.lower() and not _reserved_argument_name(name)}
    assert not unreserved, f"prologue locals a runtime argument may still take: {sorted(unreserved)}"


def test_every_imported_module_name_is_reserved():
    from flagmega.codegen.triton.runtime_binding import _reserved_argument_name

    root = Path(__file__).parents[3] / "src" / "flagmega" / "codegen" / "triton"
    names = set()
    for template in root.rglob("*.jinja"):
        for line in template.read_text().splitlines():
            line = line.strip()
            if match := re.fullmatch(r"import ([\w.]+)(?: as (\w+))?", line):
                names.add(match.group(2) or match.group(1).split(".")[0])
            elif match := re.fullmatch(r"from [\w.]+ import (.+)", line):
                names |= {part.split(" as ")[-1].strip() for part in match.group(1).split(",")}
    assert {"tl", "tle", "triton", "libdevice"} <= names
    unreserved = {name for name in names
                  if not name.startswith("_") and name == name.lower() and not _reserved_argument_name(name)}
    assert not unreserved, f"module names a runtime argument may still take: {sorted(unreserved)}"


@pytest.mark.gpu
@pytest.mark.nvidia
@pytest.mark.parametrize("name", ["shard_x", "shard_index", "block_index", "tl"])
def test_fp8_projection_with_a_reserved_activation_name_compiles_offline_for_sm120(tmp_path, monkeypatch, name):
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    flagtree_backend = pytest.importorskip("triton._flagtree_backend")
    from tests.codegen.triton.test_kernel_programs import import_source

    # The explicit offline CUDA target has no active GPU to autodetect.
    monkeypatch.setattr(flagtree_backend, "FLAGTREE_BACKEND", "nvidia")
    _, path = _artifact(tmp_path, _fp8_projection(name), "nvidia-sm120")
    kernel = import_source(path / "generated_kernels.py").flagmega_main
    types = {f"argument_{name}": "*bf16", "weight_scale": "*fp32"}
    signature = {argument: types.get(argument, "*fp8e4nv" if argument.startswith("weight") else "*bf16")
                 for argument in kernel.arg_names}
    assert f"argument_{name}" in signature
    binary = triton.compile(ASTSource(kernel, signature), target=GPUTarget("cuda", 120, 32),
                            options={"num_warps": 4})
    assert binary.metadata.num_warps == 4


def _executable_target(torch):
    """The FlagMega target of GPU 0, or None."""
    if not torch.cuda.is_available():
        return None
    if torch.version.hip:
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
        return {"gfx1201": "amd-gfx1201", "gfx1100": "amd-gfx1100"}.get(arch)
    return {(9, 0): "nvidia-sm90", (12, 0): "nvidia-sm120"}.get(tuple(torch.cuda.get_device_capability(0)))


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["shard_x", "shard_index", "block_index", "tl"])
def test_a_reserved_input_name_runs_and_matches_the_evaluator(tmp_path, name):
    torch = pytest.importorskip("torch")
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from flagmega.runtime import load
    from flagmega.runtime.module import GeneratedTirCallGraphModule

    target = _executable_target(torch)
    if target is None:
        pytest.skip("requires an NVIDIA SM90/SM120 or AMD gfx1201/gfx1100 GPU")
    module = _add(name)
    values = {name: torch.randn(K, generator=torch.Generator().manual_seed(5))}
    expected = TorchEvaluator(DictWeightResolver({})).run(module, values)[0]
    _, path = _artifact(tmp_path, module, target)
    runtime = load(path, device="cuda:0")
    output = torch.full((K, ), float("nan"), device="cuda")
    device_values = {key: value.cuda() for key, value in values.items()}
    arguments = tuple(output if spec["role"] == "result" else device_values[spec["value"]]
                      for spec in runtime.external_arguments)
    GeneratedTirCallGraphModule.prepare(runtime, *arguments)
    GeneratedTirCallGraphModule.run_into(runtime, *arguments)
    torch.cuda.synchronize()
    torch.testing.assert_close(output.cpu(), expected)


def _two_functions_with_colliding_renames():
    """`tl` renames to `argument_tl`, which another function already spells that way, at another dtype."""

    class Graph(fm.Module):

        def forward(self):
            counts = fm.tensor_type("int32", (K, ))
            worker_in = self.input("argument_tl", counts, id="argument_tl")
            doubled = fm.F.math.add(worker_in, worker_in, name="doubled")
            self.function("worker", (worker_in, ), (doubled, ), attrs={"reusable": True, "noinline": True})
            value = self.input("tl", fm.tensor_type("float32", (K, )), id="tl")
            index = self.input("index", counts, id="index")
            called = fm.F.builtin.call(index, result_type=counts, callee="worker", name="called")
            self.function("main", (value, index), (fm.F.math.add(value, value), called))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def test_cpp_argument_types_are_not_shared_by_a_renamed_and_a_real_name(tmp_path):
    from flagmega.codegen.cpp.renderer import render_cpp_source_package

    lowered = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="cpp")).compile(
        _two_functions_with_colliding_renames()).module
    render_cpp_source_package(lowered, tmp_path)
    source = (tmp_path / "generated_kernels.cpp").read_text()
    pairs = {(name, kind) for kind, name in re.findall(r"\b(float|int|int32_t)\s*\*\s*(argument_tl\w*)\s*[,)]", source)}
    assert len({name for name, _ in pairs}) == 2, pairs


def _loop_with_a_tensor_named_like_its_induction_variable():
    from flagmega.ir.ops.core import construction_scope

    b = fm.IRBuilder(dialect="high_level", stage="imported")
    vector, index = fm.tensor_type("float32", (K, )), fm.tensor_type("int64", ())
    iv, state, bias = (b.var(name, ty, id=name) for name, ty in
                       (("iv", index), ("state", vector), ("bias", vector)))
    with construction_scope(b):
        stepped = fm.F.math.add(state, bias, name="stepped")
    body = b.region("layer", (iv, state, bias), (stepped, ), iter_count=1)
    value, loop_iv = b.var("value", vector, id="value"), b.var("loop_iv", vector, id="loop_iv")
    with construction_scope(b):
        lower, upper, step = (fm.F.builtin.scalar_const(index, n, name=name)
                              for name, n in (("lower", 0), ("upper", 3), ("step", 1)))
        loop = fm.F.control.for_loop(lower, upper, step, value, body=body, captures=(loop_iv, ), name="loop")
        output = fm.F.tensors.get_item(loop, 0, name="output")
    b.function("main", (value, loop_iv), (output, ))
    return b.build(entry="main")


@pytest.mark.parametrize("target", ["nvidia-sm90", "amd-gfx1201"])
def test_an_argument_named_like_a_loop_induction_variable_is_renamed(tmp_path, target):
    _, path = _artifact(tmp_path, _loop_with_a_tensor_named_like_its_induction_variable(), target)
    source = (path / "generated_kernels.py").read_text()
    assert "loop_iv" in source  # the induction variable is still generated
    assert "argument_loop_iv" in _parameters(source)
    assert "loop_iv" not in _parameters(source)


@pytest.mark.gpu
def test_a_tensor_named_like_a_loop_induction_variable_runs_and_matches_the_evaluator(tmp_path):
    torch = pytest.importorskip("torch")
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from flagmega.runtime import load
    from flagmega.runtime.module import GeneratedTirCallGraphModule

    target = _executable_target(torch)
    if target is None:
        pytest.skip("requires an NVIDIA SM90/SM120 or AMD gfx1201/gfx1100 GPU")
    module = _loop_with_a_tensor_named_like_its_induction_variable()
    generator = torch.Generator().manual_seed(7)
    values = {"value": torch.randn(K, generator=generator), "loop_iv": torch.randn(K, generator=generator)}
    expected = TorchEvaluator(DictWeightResolver({})).run(module, values)[0]
    torch.testing.assert_close(expected, values["value"] + 3 * values["loop_iv"])
    _, path = _artifact(tmp_path, module, target)
    runtime = load(path, device="cuda:0")
    output = torch.full((K, ), float("nan"), device="cuda")
    device_values = {key: value.cuda() for key, value in values.items()}
    arguments = tuple(output if spec["role"] == "result" else device_values[spec["value"]]
                      for spec in runtime.external_arguments)
    GeneratedTirCallGraphModule.prepare(runtime, *arguments)
    GeneratedTirCallGraphModule.run_into(runtime, *arguments)
    torch.cuda.synchronize()
    torch.testing.assert_close(output.cpu(), expected)

def _suffix_lands_on_another_functions_argument():
    """`tl` takes `argument_tl`, so the real `argument_tl` is suffixed to `argument_tl_1` -- another function's name."""

    class Graph(fm.Module):

        def forward(self):
            counts = fm.tensor_type("int32", (K, ))
            vector = fm.tensor_type("float32", (K, ))
            worker_in = self.input("argument_tl_1", counts, id="argument_tl_1")
            doubled = fm.F.math.add(worker_in, worker_in, name="doubled")
            self.function("worker", (worker_in, ), (doubled, ), attrs={"reusable": True, "noinline": True})
            tl = self.input("tl", vector, id="tl")
            real = self.input("argument_tl", vector, id="argument_tl")
            index = self.input("index", counts, id="index")
            called = fm.F.builtin.call(index, result_type=counts, callee="worker", name="called")
            self.function("main", (tl, real, index), (fm.F.math.add(tl, real), called))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def _both_functions_suffix_to_the_same_name():
    """Each function independently reaches `argument_tl_1`: `main` to dodge `worker`'s name, `worker` to dedupe."""

    class Graph(fm.Module):

        def forward(self):
            counts = fm.tensor_type("int32", (K, ))
            first = self.input("argument_tl", counts, id="argument_tl")
            second = self.input("Argument_tl", counts, id="Argument_tl")
            summed = fm.F.math.add(first, second, name="summed")
            self.function("worker", (first, second), (summed, ), attrs={"reusable": True, "noinline": True})
            tl = self.input("tl", fm.tensor_type("float32", (K, )), id="tl")
            left = self.input("left", counts, id="left")
            right = self.input("right", counts, id="right")
            called = fm.F.builtin.call(left, right, result_type=counts, callee="worker", name="called")
            self.function("main", (tl, left, right), (fm.F.math.add(tl, tl), called))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


@pytest.mark.parametrize(
    "build",
    [_two_functions_with_colliding_renames, _suffix_lands_on_another_functions_argument,
     _both_functions_suffix_to_the_same_name],
    ids=["rename", "suffix", "shared_suffix"])
def test_cpp_argument_names_stay_distinct_across_functions_with_different_dtypes(tmp_path, build):
    from flagmega.codegen.cpp.renderer import render_cpp_source_package

    lowered = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="cpp")).compile(build()).module
    render_cpp_source_package(lowered, tmp_path)
    source = (tmp_path / "generated_kernels.cpp").read_text()
    types = {}
    for kind, name in re.findall(r"\b(float|int|int32_t)\s*\*\s*(argument_tl\w*)\s*[,)]", source):
        assert types.setdefault(name, kind) == kind, f"{name} is declared as both {types[name]} and {kind}"
    assert {"float", "int"} <= {"int" if k in ("int", "int32_t") else k for k in types.values()}


def _pool_name_meets_an_external_name():
    """The implicit `workspace` pool of `main` must not take `workspace_1`, the formal of `worker`."""

    class Graph(fm.Module):

        def forward(self):
            vector = fm.tensor_type("float32", (K, ))
            formal = self.input("workspace_1", vector, id="workspace_1")
            scaled = fm.F.math.add(formal, formal, name="scaled")
            self.function("worker", (formal, ), (scaled, ), attrs={"reusable": True, "noinline": True})
            first = self.input("workspace", vector, id="workspace")
            second = self.input("Workspace", vector, id="Workspace")
            total = fm.F.math.add(first, second, name="total")
            once = fm.F.builtin.call(total, result_type=vector, callee="worker", name="once")
            twice = fm.F.builtin.call(once, result_type=vector, callee="worker", name="twice")
            self.function("main", (first, second), (twice, ))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def test_cpp_pool_names_stay_distinct_from_external_argument_names(tmp_path):
    from flagmega.codegen.cpp.renderer import render_cpp_source_package

    lowered = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="cpp")).compile(
        _pool_name_meets_an_external_name()).module
    render_cpp_source_package(lowered, tmp_path)
    source = (tmp_path / "generated_kernels.cpp").read_text()
    types = {}
    for kind, name in re.findall(r"\b(unsigned char|float|int)\s*\*\s*(\w+)\s*[,)]", source):
        assert types.setdefault(name, kind) == kind, f"{name} is declared as both {types[name]} and {kind}"
    assert "unsigned char" in types.values(), "the case no longer needs a workspace pool"


def _names_that_differ_only_in_case():
    """`x` and `X` lowercase to the same spelling; the two functions give it different dtypes."""

    class Graph(fm.Module):

        def forward(self):
            counts = fm.tensor_type("int32", (K, ))
            formal = self.input("X", counts, id="X")
            doubled = fm.F.math.add(formal, formal, name="doubled")
            self.function("worker", (formal, ), (doubled, ), attrs={"reusable": True, "noinline": True})
            value = self.input("x", fm.tensor_type("float32", (K, )), id="x")
            index = self.input("index", counts, id="index")
            called = fm.F.builtin.call(index, result_type=counts, callee="worker", name="called")
            self.function("main", (value, index), (fm.F.math.add(value, value), called))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


# Names that collide after sanitizing, with the reserved, generated and suffixed spellings of this module.
_ADVERSARIAL_NAMES = ("tl", "Tl", "tle", "argument_tl", "Argument_tl", "argument_tl_1", "argument_tl_2", "workspace",
                      "Workspace", "workspace_1", "workspace_2", "rdata", "Rdata", "device_dptr", "shard_x",
                      "argument_shard_x", "loop_iv", "x", "x_1", "X", "float", "argument_float", "new", "ftt_source",
                      "1abc", "a-b", "a_b")


def _random_names_graph(seed):
    import random

    rng = random.Random(seed)
    pool = list(_ADVERSARIAL_NAMES)
    rng.shuffle(pool)
    take = iter(pool)

    class Graph(fm.Module):

        def forward(self):
            workers = []
            for index in range(rng.randint(1, 2)):
                ty = fm.tensor_type(rng.choice(("float32", "int32")), (K, ))
                formals = [self.input(name, ty, id=name) for name in (next(take) for _ in range(rng.randint(1, 2)))]
                total = fm.F.math.add(formals[0], formals[-1], name=f"worker{index}_total")
                self.function(f"worker{index}", tuple(formals), (total, ), attrs={"reusable": True, "noinline": True})
                workers.append((f"worker{index}", ty, len(formals)))
            inputs, outputs = [], []
            for callee, ty, count in workers:
                arguments = []
                for position in range(count):
                    name = next(take, f"extra_{callee}_{position}")
                    arguments.append(self.input(name, ty, id=name))
                inputs.extend(arguments)
                current = arguments[0]
                for repeat in range(rng.randint(1, 2)):
                    current = fm.F.builtin.call(*(arguments if repeat == 0 else (current, ) * count), result_type=ty,
                                                callee=callee, name=f"{callee}_call{repeat}")
                outputs.append(current)
            self.function("main", tuple(inputs), tuple(outputs))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def _assert_one_type_per_cpp_name(tmp_path, module):
    from flagmega.codegen.cpp.renderer import render_cpp_source_package

    lowered = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="cpp")).compile(module).module
    render_cpp_source_package(lowered, tmp_path)
    types = {}
    for kind, name in re.findall(r"\b(unsigned char|float|int|int32_t)\s*\*\s*(\w+)\s*[,)]",
                                 (tmp_path / "generated_kernels.cpp").read_text()):
        kind = "int" if kind == "int32_t" else kind
        assert types.setdefault(name, kind) == kind, f"{name} is declared as both {types[name]} and {kind}"


def test_cpp_names_that_differ_only_in_case_are_not_shared_across_dtypes(tmp_path):
    _assert_one_type_per_cpp_name(tmp_path, _names_that_differ_only_in_case())


# The first five failed on earlier revisions of the allocator; the rest are ordinary draws.
@pytest.mark.parametrize("seed", [5135, 5046, 5171, 5186, 5063, 1, 2, 3])
def test_cpp_argument_names_keep_one_type_for_adversarial_names(tmp_path, seed):
    _assert_one_type_per_cpp_name(tmp_path, _random_names_graph(seed))


_NATIVE_NAMES = ("tl", "Tl", "tle", "argument_tl", "Argument_tl", "argument_tl_1", "workspace", "Workspace",
                 "workspace_1", "workspace_2", "rdata", "block_local_data", "device_dptr", "shard_x", "loop_iv", "x",
                 "X", "x_1", "float", "new", "ftt_source", "a-b", "a_b", "y", "Y", "d", "a_vectorized_compute")


def _random_native_program_graph(seed):
    """Reusable layers whose operators run on different execution meshes, so the C++ backend emits native programs.

    Formals, caller inputs and operator names are all drawn from `_NATIVE_NAMES`: an operator's name becomes a
    runtime argument of its program just like a formal does.
    """
    import random

    from flagmega.ir.ops.core import construction_scope

    rng = random.Random(seed)
    pool = list(_NATIVE_NAMES)
    rng.shuffle(pool)
    take = iter(pool)
    extra = iter(f"n{index}" for index in range(100))

    def name():
        return next(take, None) or next(extra)

    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    meshes = ((8, 16), "*", (4, 16))
    layers = []
    for layer in range(rng.randint(1, 2)):
        ty = fm.tensor_type(rng.choice(("float32", "int32")), (4096, ))
        x, y = (builder.var(n, ty, id=n) for n in (name(), name()))
        with construction_scope(builder):
            current = x
            for step in range(rng.randint(2, 3)):
                current = fm.F.math.add(current, y, name=name(), metadata={"execution_mesh": meshes[step % 3]})
        builder.function(f"layer{layer}", (x, y), (current, ), attrs={"reusable": True})
        layers.append((f"layer{layer}", ty))
    inputs, outputs = [], []
    for callee, ty in layers:
        value, increment = (builder.var(n, ty, id=n) for n in (name(), name()))
        inputs += [value, increment]
        current = value
        for repeat in range(rng.randint(1, 2)):
            current = builder.call("builtin.call", (current, increment), ty, id=f"{callee}_call{repeat}",
                                   attrs={"callee": callee})
        outputs.append(current)
    builder.function("main", tuple(inputs), tuple(outputs))
    return builder.build(entry="main")


# 9003, 9004 and 9006 failed before the package-wide allocation; the rest are ordinary draws.
@pytest.mark.parametrize("seed", [9003, 9004, 9006, 0, 1, 2])
def test_cpp_native_program_argument_names_keep_one_type(tmp_path, seed, monkeypatch):
    from flagmega.codegen.cpp import programs

    native = []
    describe = programs.describe_cpp_programs
    monkeypatch.setattr(programs, "describe_cpp_programs", lambda *a, **k: native.append(1) or describe(*a, **k))
    _assert_one_type_per_cpp_name(tmp_path, _random_native_program_graph(seed))
    assert native, "the graph no longer reaches the native program path"


def _pool_names_by_function(lowered):
    from flagmega.codegen.triton.runtime_binding import describe_function_runtime_binding

    return {function: [(pool["name"], pool["storage"])
                       for pool in describe_function_runtime_binding(lowered, function_name=function)["pools"]]
            for function in lowered.function_map}


@pytest.mark.parametrize("target", ["nvidia-sm90", "nvidia-sm120", "amd-gfx1201"])
def test_a_runtime_pool_keeps_its_storage_name_when_an_argument_is_spelled_like_it(tmp_path, target):
    # Kernel templates, the paged-attention mesh validator and the IQ4 call-graph entry read the pool
    # as `workspace` / `rdata` literally, so it must not be moved to a suffix by a user's argument.
    lowered, path = _artifact(tmp_path, _pool_name_meets_an_external_name(), target)
    pools = [pool for function in _pool_names_by_function(lowered).values() for pool in function]
    assert ("workspace", "workspace") in pools
    assert all(name == storage for name, storage in pools), pools
    source = (path / "generated_kernels.py").read_text()
    assert "workspace" in _parameters(source)
    assert {"argument_workspace", "workspace_1"} <= _parameters(source)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_pool_names_equal_storage_names_for_adversarial_names(seed):
    lowered = Compiler(CompileOptions(target="nvidia-sm90")).compile(_random_names_graph(seed)).module
    for function, pools in _pool_names_by_function(lowered).items():
        assert all(name == storage for name, storage in pools), (function, pools)


@pytest.mark.gpu
def test_a_workspace_pool_beside_arguments_spelled_like_it_runs_and_matches_the_evaluator(tmp_path):
    torch = pytest.importorskip("torch")
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from flagmega.runtime import load
    from flagmega.runtime.module import GeneratedTirCallGraphModule

    target = _executable_target(torch)
    if target is None:
        pytest.skip("requires an NVIDIA SM90/SM120 or AMD gfx1201/gfx1100 GPU")
    module = _pool_name_meets_an_external_name()
    generator = torch.Generator().manual_seed(11)
    values = {"workspace": torch.randn(K, generator=generator), "Workspace": torch.randn(K, generator=generator)}
    expected = TorchEvaluator(DictWeightResolver({})).run(module, values)[0]
    torch.testing.assert_close(expected, 4 * (values["workspace"] + values["Workspace"]))
    _, path = _artifact(tmp_path, module, target)
    runtime = load(path, device="cuda:0")
    output = torch.full((K, ), float("nan"), device="cuda")
    device_values = {key: value.cuda() for key, value in values.items()}
    arguments = tuple(output if spec["role"] == "result" else device_values[spec["value"]]
                      for spec in runtime.external_arguments)
    GeneratedTirCallGraphModule.prepare(runtime, *arguments)
    GeneratedTirCallGraphModule.run_into(runtime, *arguments)
    torch.cuda.synchronize()
    torch.testing.assert_close(output.cpu(), expected)


@pytest.fixture
def renamed_pools(monkeypatch):
    """Give every runtime pool a name other than its storage's, to find code that reads the literal spelling."""
    from flagmega.codegen.triton import runtime_binding

    allocate = runtime_binding._package_argument_names

    def renamed(*args, **kwargs):
        names, pools = allocate(*args, **kwargs)
        return names, {storage: f"{storage}_pool" for storage in pools}

    monkeypatch.setattr(runtime_binding, "_package_argument_names", renamed)


@pytest.mark.parametrize("target", ["nvidia-sm90", "nvidia-sm120", "amd-gfx1201"])
def test_generated_triton_follows_the_pool_name_runtime_binding_assigned(tmp_path, target, renamed_pools):
    lowered, path = _artifact(tmp_path, _pool_name_meets_an_external_name(), target)
    pools = [pool for function in _pool_names_by_function(lowered).values() for pool in function]
    assert ("workspace_pool", "workspace") in pools
    parameters = _parameters((path / "generated_kernels.py").read_text())
    assert {"workspace_pool", "argument_workspace"} <= parameters


@pytest.mark.parametrize("target", ["nvidia-sm90", "nvidia-sm120"])
def test_package_descriptor_names_each_pool_by_its_assigned_argument(target, renamed_pools):
    from flagmega.codegen.triton.tir_package import describe_tir_package

    lowered = Compiler(CompileOptions(target=target)).compile(_pool_name_meets_an_external_name()).module
    descriptor = describe_tir_package(lowered)
    assert descriptor["pool_arguments"] == {"workspace": "workspace_pool"}
    calls = [call for program in descriptor.get("programs", ()) for call in program["render_calls"]]
    calls += list(descriptor.get("render_calls", ()))
    assert calls and all(call["pool_arguments"].get("workspace", "workspace_pool") == "workspace_pool" for call in calls)
    assert any(call["pool_arguments"] for call in calls)


@pytest.mark.parametrize("argument", ["workspace", "workspace_pool", "scratch_7"])
def test_paged_attention_mesh_identifies_the_workspace_pool_by_storage_not_by_spelling(argument):
    from flagmega.codegen.triton.paged_attention_mesh import _workspace_view

    binding = {"runtime_argument": argument,
               "abi": {"memory_sharing_scope": "chip", "storage": "workspace", "pool_byte_offset": 64,
                       "scalar_dtype": "float32", "scalar_itemsize": 4, "scalar_lane_count": 1,
                       "alignment_bytes": 16}}
    assert _workspace_view(binding, "float32", 1, 8) == (64, 64 + 8 * 4)
    other_storage = {**binding, "abi": {**binding["abi"], "storage": "rdata"}}
    with pytest.raises(Exception, match="CHIP workspace view"):
        _workspace_view(other_storage, "float32", 1, 8)
    unnamed = {**binding, "runtime_argument": None}
    with pytest.raises(Exception):
        _workspace_view(unnamed, "float32", 1, 8)


@pytest.mark.gpu
def test_a_renamed_workspace_pool_runs_and_matches_the_evaluator(tmp_path, renamed_pools):
    test_a_workspace_pool_beside_arguments_spelled_like_it_runs_and_matches_the_evaluator(tmp_path)
