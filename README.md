# JuMPy

[![Documentation](https://img.shields.io/badge/docs-latest-blue.svg)](https://nexor-optimization.github.io/JuMPy/)
[![CI](https://github.com/NexOR-Optimization/JuMPy/actions/workflows/ci.yml/badge.svg)](https://github.com/NexOR-Optimization/JuMPy/actions/workflows/ci.yml)

A Python interface to [JuMP](https://github.com/jump-dev/JuMP.jl) and [GenOpt](https://github.com/blegat/GenOpt.jl), with native [MathOptInterface](https://github.com/jump-dev/MathOptInterface.jl) sets.

JuMPy lets you build optimization models from Python using native JuMP and GenOpt expressions behind thin Python handles. The Julia backend handles expression construction, constraint expansion, and solving.

## Why JuMPy?

Python modeling libraries like Pyomo and CVXPY construct models at Python speed. For large-scale problems with millions of constraints, model construction can take longer than solving. JuMPy eliminates this bottleneck.

The key idea: most large models are a small number of **constraint groups** — a parametric template repeated over a large index set. JuMPy builds one expression template per group in Python, then [GenOpt](https://github.com/blegat/GenOpt.jl) expands it into individual constraints in compiled Julia.

```mermaid
flowchart LR
    subgraph Python ["Python (JuMPy)"]
        templates["Few expression templates\n(built once, cheap)"]
        solution["Solution values"]
    end

    subgraph Julia ["Compiled Julia (juliac)"]
        genopt["GenOpt\nexpands into millions\nof constraints (fast)"]
        moi["MathOptInterface"]
        highs["HiGHS solver"]
        result["Native value queries"]

        genopt --> moi --> highs --> result
    end

    templates -- "FFI" --> genopt
    result -- "FFI" --> solution
```

The Python workload is proportional to the **number of groups**, not the number of constraints.

## Benchmarks

The [JuMP paper benchmark suite](benchmarks/paper/README.md) compares JuMP cached,
JuMP direct, JuMP direct + GenOpt, and `jumpy.highs` on the same HiGHS backend.
String names are disabled; all runs use one thread. Timings include construction
and solver ingestion with presolve disabled and a zero solve time limit.
Compilation, warm-up, garbage collection before each sample, and model disposal
are outside the timer.

The runner preserves every sample in CSV/JSON and generates a Markdown table,
Mermaid bar charts, and optional SVG/PNG plots. The Python / grouped Julia ratio
compares the two paths that share GenOpt; a ratio near 1 means Python's template
construction and native calls add little to the total time.

Recorded on an Intel i7-12700K with Julia 1.13.3, JuMP 1.32.1, GenOpt 0.2.5
(`bl/juliac-safe`, `65e7c41`), and HiGHS.jl 1.26.1. Median of three warmed samples;
lower is better:

| Model | n | Variables | JuMP cached | JuMP direct | JuMP direct + GenOpt | JuMPy.HiGHS | Python / grouped Julia |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LQCP | 100 | 10,301 | 45.9 ms | 36.1 ms | **35.1 ms** | 38.3 ms | 1.09× |
| LQCP | 250 | 63,251 | 326.9 ms | 227.3 ms | **157.5 ms** | 178.8 ms | 1.13× |
| LQCP | 500 | 251,501 | 1,414.4 ms | 877.7 ms | **683.3 ms** | 696.4 ms | 1.02× |
| LQCP | 1000 | 1,003,001 | 6,476.7 ms | 4,083.4 ms | 2,883.7 ms | **2,829.8 ms** | 0.98× |

![HiGHS model construction timings](benchmarks/paper/results/highs-2026-11-01/comparison.svg)

At 251k and one million variables, JuMPy and grouped Julia are within 2% in this
run. At the smaller sizes, JuMPy takes 9–13% longer. These measurements support
similar throughput for the larger grouped models. HiGHS cannot accept the
facility model's quadratic constraints, so this solver comparison uses LQCP.

[CSV and individual samples](benchmarks/paper/results/highs-2026-11-01),
[generated Mermaid chart](benchmarks/paper/results/highs-2026-11-01/charts.md).

## Installation

This branch's native JuMP/GenOpt integration is a prototype. Building the
compiled interface uses GenOpt's `bl/juliac-safe` branch and the JuMP/MOI
compiler branches. See the
[local development setup](julia/README.md#building).

```
pip install jumpy-opt-highs
```

The distribution is named `jumpy-opt` since `jumpy` is taken on PyPI; the
package is still imported as `jumpy`. It is pure Python, and each compiled
backend is a separate distribution that requires it:

| Install | Interface |
|---|---|
| `pip install jumpy-opt` | none: the modeling API only |
| `pip install jumpy-opt-highs` | `import jumpy.highs`: compiled HiGHS |
| `pip install jumpy-opt-nexor` | `import jumpy.nexor`: compiled NexOR client |
| `pip install 'jumpy-opt[juliacall]'` | `import jumpy.juliacall`: any solver of a Julia installation |

Each compiled backend embeds its own Julia runtime, so a process imports only
one of them. They need neither a Julia installation nor `juliacall`: their wheels for
Linux x86_64 and macOS arm64 ship a precompiled solver backend built with
[juliac](https://docs.julialang.org/en/v1/devdocs/juliac/). On other platforms,
use JuliaCall or [build the backend](julia/README.md#building).

Choose the interface when importing:

```python
import jumpy.highs as jp       # Compiled HiGHS
# Or: import jumpy.juliacall as jp  # Requires pip install 'jumpy-opt[juliacall]'
```

Both expose the same modeling helpers and `Model()`, without a `backend`
argument. `jumpy.Model` is no longer exported. Use one interface per process;
the two Julia runtimes do not share objects.

Compiled HiGHS includes its solver in `jp.Model()`. JuliaCall follows JuMP's
constructors instead. With HiGHS installed in the JuliaCall environment:

```python
import jumpy.juliacall as jp
from juliacall import Main as jl

jl.seval("import HiGHS")
empty = jp.Model()  # JuMP.Model(): no solver
model = jp.Model(jl.HiGHS.Optimizer)  # JuMP.Model(HiGHS.Optimizer)
direct = jp.direct_model(jl.HiGHS.Optimizer())  # JuMP.direct_model(instance)
```

Cached JuliaCall models register GenOpt's bridges. `direct_model` uses the
optimizer as supplied, without a cache or added bridges. The constructors
preserve JuMP's solver-output defaults.

## Compiled backends of other solvers

A solver with a MathOptInterface wrapper in Julia becomes a compiled backend
with a short Julia recipe, without Python code: `julia/build_backend.py` builds
it into a wheel `jumpy-opt-<name>` that provides `import jumpy.<name>`. The
backend exposes the sets that the solver supports, including those of other
packages, such as the vehicle-routing sets of MathOptVRP. For example, with the
recipe of the [Vroom](https://github.com/NexOR-Optimization/Vroom.jl) solver:

```python
import jumpy.vroom as jp

VRP = jp.MathOptVRP
model = jp.Model()
nodes = model.variables((4, 2), VRP.Partition(4, 2))  # 4 customers, 2 trucks
model.objective = jp.minimize(sum(
    VRP.op_sum_distances(distances, jp.vcat(5, nodes[:, j], 5)) for j in range(2)
))
model.optimize()
```

See [julia/README.md](julia/README.md#backends) to write a recipe.

## Remote solvers through NexOR

Use `import jumpy.nexor as jp` to select the compiled NexOR client. It exposes
the same modeling helpers, native MOI scalar sets and result queries as
`jumpy.highs`. Each model reads `NEXOR_API_KEY` and `NEXOR_SERVER_URL` (default
`https://api.nexoropt.com`). Select the remote solver, and set its options, as
optimizer attributes:

```python
import jumpy.nexor as jp

model = jp.Model()
model.set_attribute("solver", "HiGHS")
model.set_attribute("presolve", "off")
```

The solver runs on the server; the Python process loads a compiled client
library. `set_attribute` accepts `str`, `bool`, `int` and `float` values in every
backend, as `JuMP.set_attribute`.

Build instructions are in [julia/README.md](julia/README.md#nexor-client).
Use a separate Python process for each compiled backend or JuliaCall runtime.

### Solve a NexOR model locally

Use the compiled NexOR backend to write a MathOptFormat file and load the
solution JSON into the original Python model. The solver runs in a separate
Julia process with HiGHS, MathOptInterface and NexOR installed.

Save this solver script as `solve_mof.jl`.

```julia
import HiGHS
import MathOptInterface as MOI
import NexOR

mof = MOI.FileFormats.MOF.Model()
MOI.read_from_file(mof, ARGS[1])
solver = MOI.instantiate(HiGHS.Optimizer; with_bridge_type = Float64)
indices = MOI.copy_to(solver, mof)
MOI.optimize!(solver)
NexOR.write_solution(ARGS[2], solver, mof, indices)
```

```python
import subprocess

import jumpy.nexor as jp

model = jp.Model()
x = model.variable(lower=2)
y = model.variable(lower=3)
model.objective = jp.minimize(x + y)
model.write_mof("problem.mof.json")
subprocess.run(
    ["julia", "solve_mof.jl", "problem.mof.json", "solution.json"],
    check=True,
)
model.load_solution("solution.json")
print(model.objective_value())  # 5.0
print(model.value(x), model.value(y))  # 2.0 3.0
```

Keep the Python model unchanged between writing the problem and loading the
solution. The JSON file stores statuses, available objective values and the
first result's variable primals in the order of the exported file.

## Quick start

```python
import jumpy.highs as jp

m = jp.Model()
x = m.variables(100, lower=0, name="x")

# A constraint group: 99 constraints from one template
i = m.iterator(range(99))
m.constraint_group(x[i] + x[i + 1] <= 10)

m.objective = jp.minimize(x[0] + x[1])
m.optimize()

print(m.value(x[0]))
```

## Constraint groups

Constraint groups are the core feature. Instead of building constraints one by one in Python, you write a single expression template with symbolic iterators.

`m.constraint_group(template)` is an alias for `m.constraint(template)`: GenOpt
recognizes iterator expressions and handles their expansion in Julia.

### Basic group

```python
i = m.iterator(range(1000000))
m.constraint_group(x[i] <= 10)
# One template in Python → 1,000,000 constraints in Julia
```

### Multi-dimensional

```python
i = m.iterator(range(100))
j = m.iterator(range(100))
m.constraint_group(x[100 * i + j] >= 0)
# 10,000 constraints from one template
```

### With data

```python
costs = m.parameter([...], name="costs")
demand = m.parameter([...], name="demand")

i = m.iterator(range(n))
m.constraint_group(costs[i] * x[i] >= demand[i])
```

### Nonlinear

```python
i = m.iterator(range(n))
m.constraint_group(jp.sin(x[i]) + jp.exp(x[i]) <= 1.0)
```

These functions construct nonlinear expressions; the chosen solver must support
them. HiGHS does not support the nonlinear constraints in this example.

### Individual constraints

For one-off constraints that don't need grouping:

```python
m.constraint(x[0] + x[1] == 5)
```

You can also pass an expression and an actual MOI set:

```python
m.constraint(x[0] + x[1], jp.MOI.LessThan(5.0))

z = m.variable()
m.constraint(z, jp.MOI.Integer())
```

The compiled interface exposes `LessThan`, `GreaterThan`, `EqualTo`, `ZeroOne`,
and `Integer`. These constructors create native Julia sets, not Python copies
of their definitions. JuliaCall's `jp.MOI` is the actual Julia module. Sets
must come from the same interface as the model. Comparisons, variable bounds,
and constraint groups use the same native sets internally.

Comparison syntax is shorthand: `m.constraint(z <= 1)` delegates to
`m.constraint(z, jp.MOI.LessThan(1.0))`. In either form, a bare variable remains
an MOI variable constraint (a bound or integrality restriction). Use an
expression such as `z + 0` when you want an affine row instead of a bound.

## API reference

### Model

| Method | Description |
|---|---|
| `m = jp.Model()` | Create a HiGHS model (compiled) or a solver-free model (JuliaCall) |
| `m = jp.Model(optimizer_constructor)` | Create a cached JuliaCall model with an optimizer factory |
| `m = jp.direct_model(optimizer)` | Create a direct JuliaCall model from an optimizer instance |
| `m.variables(n, lower=, upper=, name=, binary=, integer=)` | Add `n` variables, returns a `VariableVector` |
| `m.variable(lower=, upper=, name=, binary=, integer=)` | Add a single variable |
| `m.constraint_group(template)` | Add a constraint group and return its opaque reference |
| `m.constraint(con)` | Add a scalar constraint or iterator-based group and return its reference |
| `m.constraint(func, jp.MOI.LessThan(rhs))` | Add a scalar function-in-set constraint and return its reference |
| `m.objective = jp.minimize(expr)` | Set a minimization objective |
| `m.objective = jp.maximize(expr)` | Set a maximization objective |
| `m.iterator(range(n))` | An index set for constraint groups |
| `m.parameter(values, name=)` | A data vector, symbolically indexable |
| `m.lazy_sum(template)` | Retain a symbolic sum's template and iterators in GenOpt |
| `m.optimize()` | Solve the model |
| `m.set_time_limit_sec(seconds)` | Set a positive finite solve time limit in seconds; `None` clears it |
| `m.unset_time_limit_sec()` | Clear the solve time limit |
| `m.value(expr)` | Query the current native value of a variable or scalar expression |
| `m.dual(constraint)` | Query a scalar constraint's raw MOI dual when a dual solution exists |

Keep the reference returned by `m.constraint(...)` to query its dual after an
LP solve. Duals follow MOI's sign convention: a `<=` row has a nonpositive dual
even for maximization, so negate it for a maximization capacity shadow price.
MIPs normally have no duals; solve a continuous relaxation separately. Constraint
groups return references too, but a group has no single scalar dual.

### Expressions

`m.lazy_sum(template)` retains a repeated expression as a native GenOpt
`LazySum`. Solvers such as ExaModels can consume its structure without
expanding all terms first. For example, with ExaModels and MadNLP
installed in the JuliaCall environment:

```python
import jumpy.juliacall as jp
from juliacall import Main as jl

jl.seval("using ExaModels, MadNLP")
m = jp.Model(lambda: jl.ExaModels.Optimizer(jl.MadNLP.madnlp))
x = m.variables(3, lower=0)
cost = m.parameter([2, 3, 4])
i = m.iterator(range(3))
m.objective = jp.minimize(m.lazy_sum(cost[i] * x[i]))
```

The zero-argument Python factory lets JuMP construct the optimizer with its
solver function.
`lazy_sum` accepts a symbolic template, not a Python iterable or generator. With
HiGHS, GenOpt lowers affine lazy sums and quadratic lazy-sum objectives to
ordinary solver functions. Python's built-in `sum()` remains available for
explicit sums.

Variables and iterators support standard arithmetic (`+`, `-`, `*`, `/`, `**`) and comparisons (`<=`, `>=`, `==`). Nonlinear functions are available as:

```python
jp.sin(x)   jp.cos(x)   jp.exp(x)
jp.log(x)   jp.sqrt(x)  jp.jp_abs(x)
```

Operations construct native JuMP expressions. JuMP determines whether an
expression is affine, quadratic, or nonlinear; Python does not classify it.
Integer literals remain integers, so `x ** 2` uses JuMP's quadratic arithmetic;
`x ** 2.0` follows its floating-exponent nonlinear arithmetic.
HiGHS supports linear constraints and convex quadratic objectives, such as
`m.objective = jp.minimize((x - 2) ** 2)`. Unsupported constraints and objectives
raise errors.

### Symbolic indexing

`VariableVector` and `Parameter` support both concrete and symbolic indexing:

```python
x[0]          # concrete: returns a Variable
x[i]          # symbolic: a getindex template node over the block
x[10*i + j]   # symbolic arithmetic on the index

costs[0]      # concrete: returns a float
costs[i]      # symbolic: a getindex template node over the data
```

Each variable array wraps its own native Julia array. Indices are local to that
array, with Python's zero-based and negative integer indexing. Adding another
array does not extend the first one's valid indices.

After solving, `m.value(x[0])` and `m.value(2 * x[0] + 1)` query JuMP directly.
There is no Python column-number mapping or copied solution cache.

## Architecture

JuMPy has two layers:

1. **Python package** (`jumpy`): Operator overloading calls native Julia operations eagerly. Python retains opaque expression references, without an expression tree or affine/nonlinear classification.

2. **Julia modeling layer**: JuMP constructs variables, expressions, constraints, and objectives. GenOpt builds iterator templates and expands them through its MOI bridge. The compiled interface exposes this layer through a small C ABI; JuliaCall invokes the same source directly.

Both backends use the same solver-independent Julia module,
[`JuMPyModel.jl`](julia/src/JuMPyModel.jl). JuliaCall loads this source from the
Python package; JuliaC compiles it into the backend image. Expressions are
native JuMP/GenOpt objects and sets are native MOI objects. This shares source
code, not live objects between separate Julia runtimes. The compiled build uses
`--trim=unsafe-warn`.

```
src/jumpy/
├── highs.py, nexor.py    # Public compiled interfaces, generated by julia/build_backend.py
├── _facade.py            # Their Model() and the namespaces of their sets, such as MOI
├── _registry.py          # Native sets and operators described by a compiled library
├── juliacall.py          # Public JuliaCall interface: Model() and Julia's MOI
├── expressions.py        # Native expression handles and operator overloading
├── bridge_juliacall.py   # Native modeling operations via juliacall
├── backend.py            # Compiled modeling operations via ctypes
├── julia/JuMPyModel.jl    # In wheels: shared source from julia/src/JuMPyModel.jl
├── _backends/<name>/     # In jumpy-opt-<name>: the JuliaC bundle (julia/build_backend.py)
└── model.py              # Model class: variables, groups, objective, solve
```

## How it maps to Julia

| Python | Julia |
|---|---|
| `m.iterator(range(n))` | A native GenOpt iterator |
| `x[i]` (symbolic) | GenOpt symbolic indexing of JuMP variables |
| `x[i] + x[i+1] <= 10` | A GenOpt expression template and native `MOI.LessThan` set |
| `m.constraint(...)` / `m.constraint_group(...)` | JuMP constraint construction; GenOpt's bridge expands iterator templates |
| `m.parameter([...])` | Data vector, `getindex` resolved during expansion |

## Development

```bash
# Run the pure-Python tests (uses uv: https://docs.astral.sh/uv/)
uv run --group tests pytest tests/test_expressions.py tests/test_backend.py tests/test_MILP.py

# Build the compiled backend (see julia/README.md), then:
uv run --group tests pytest tests/test_solve.py

# Or through juliacall (needs no compiled library):
JUMPY_BACKEND=juliacall uv run --group tests --extra juliacall pytest tests/test_solve.py

# Run example
uv run examples/basic.py
```

The compiled backend lives in [`julia/`](julia/): a Julia package
(`JuMPyHiGHS`) exposing native JuMP/GenOpt model construction with HiGHS through
C entry points, compiled with
[JuliaC](https://github.com/JuliaLang/JuliaC.jl). See
[`julia/README.md`](julia/README.md) for the C ABI and build instructions.

## Related projects

- [JuMP](https://github.com/jump-dev/JuMP.jl) — the Julia optimization modeling language
- [MathOptInterface](https://github.com/jump-dev/MathOptInterface.jl) — JuMP's solver abstraction layer
- [GenOpt](https://github.com/blegat/GenOpt.jl) — constraint group expansion
- [HiGHS](https://highs.dev/) — open-source LP/MIP solver

## JuMP paper benchmarks

Iterator-based ports of the JuMP paper models, reproducible comparisons, and
recorded timings are in [benchmarks/paper](benchmarks/paper/README.md).

## License

MIT
