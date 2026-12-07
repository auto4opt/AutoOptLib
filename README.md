# AutoOptLib

**Version 3.2.0** · Python · Apache License 2.0

AutoOptLib designs metaheuristic optimization algorithms for user-defined problems.
It represents algorithms as executable graphs, searches their structures, operator
combinations and parameters, and runs the resulting algorithms through a shared
Python or native C++ execution engine.

- **Graph programming model:** construct algorithms with `Operator`, `Stage`,
  `Pathway` and `AlgorithmGraph`, or specify an admissible `DesignSpace`.
- **89 reusable operators:** selection, crossover, search, replacement, archives
  and state updates for continuous, discrete and permutation optimization.
- **Native CPU execution:** shared compiled operators, batch computation, SIMD
  where supported, and memory reuse. A Python backend remains available.

The supported graph grammar has one or two pathways and one or two stages per
pathway; a second stage follows crossover with mutation. It is not an arbitrary
control-flow graph. See the [programming model](docs/graph-programming-model.md).

## Install

Python 3.9 or later is required. Install this release directly from GitHub:

```sh
python -m pip install "git+https://github.com/auto4opt/AutoOptLib.git@v3.2.0"
```

Or clone the repository and install locally:

```sh
git clone https://github.com/auto4opt/AutoOptLib.git
cd AutoOptLib
python -m pip install .
```

Installation attempts to build the optional native extensions using a C++17
compiler. On Linux/macOS, use `AUTOOPTLIB_BUILD_NATIVE=0 python -m pip install .`
to install only the Python backend. Explicit native execution requires a
successful native build. See [CPU execution](docs/cpu-execution.md).

Optional dependencies include `.[cpu]` for Numba objective compilation and
`.[benchmarks]` for the BBOB and PBO adapters. Objective functions are supplied
by [IOHexperimenter](https://github.com/IOHprofiler/IOHexperimenter).

Run a small design-and-solve example for either suite:

```sh
python -m pip install '.[benchmarks]'
python examples/design_and_solve.py --suite bbob --function 1 --output outputs/bbob
python examples/design_and_solve.py --suite pbo --function 1 --output outputs/pbo
```

The adapters accept BBOB function IDs 1–24 and PBO function IDs 1–23. Use
`IOHInstance` to select a dimension, instance ID, repeat or evaluation budget.

## Local MCP

The optional local MCP server lets a compatible client design, run and chart
algorithms on your computer. It requires Python 3.10 or later. From a fresh
GitHub checkout, run these commands on macOS or Linux:

```sh
git clone --branch v3.2.0 https://github.com/auto4opt/AutoOptLib.git
cd AutoOptLib
python3 -m venv .venv-mcp
AUTOOPTLIB_BUILD_NATIVE=0 .venv-mcp/bin/python -m pip install '.[mcp]'
.venv-mcp/bin/python examples/local_mcp.py
```

The example starts the MCP server, designs an algorithm on Sphere, and uses
the resulting JSON to solve a new instance. It prints the objective and the
local artifact paths. On Windows, use `py -3 -m venv .venv-mcp` and
`.venv-mcp\Scripts\python.exe` for installation and the example. The server
command for MCP clients is `.venv-mcp\Scripts\autooptlib-mcp.exe`.

With Codex, register the server and reload the client's MCP configuration:

```sh
codex mcp add autooptlib -- "$PWD/.venv-mcp/bin/autooptlib-mcp"
```

Other stdio MCP clients can use the same absolute command path. Try asking
the model: “Use AutoOptLib to design an optimizer on 10-dimensional Sphere and
test it on 20-dimensional Sphere.” The [MCP usage guide](docs/local-mcp.md)
shows how to use BBOB, PBO, custom problems, algorithm graphs, components and
charts. The [custom problem guide](docs/custom-problems.md) describes the
default feasibility-first constraint handling.

## Design an algorithm

```python
from autooptlib import DesignSpace, autoopt, make_problem

problem = make_problem(
    lambda x, data: float((x * x).sum()),
    bounds=(-5.0, 5.0),
)
space = DesignSpace(
    choose=("choose_tournament", "choose_random"),
    search=("cross_point_one", "search_mu_uniform", "search_de_random"),
    update=("update_greedy", "update_pairwise"),
    max_pathways=2,
    max_stages=2,
    population_sizes=(10, 20),
    offspring_sizes=(10, 20),
)
algorithms, trace = autoopt(
    Mode="design",
    Problem=problem,
    InstanceTrain=[8],
    InstanceTest=[12],
    DesignSpace=space,
    ProbN=20,
    ProbFE=100,
    AlgN=1,
    AlgFE=4,
    AlgRuns=1,
    Seed=2026,
    OutputDir="outputs/design",
)
```

These small budgets demonstrate the API. Set budgets appropriate to your own
problem before assessing performance. `ProbFE` limits objective evaluations per
algorithm run. `AlgFE` limits candidate proposals during design.

## Execute a designed algorithm

```python
from autooptlib import autoopt, load_algorithm, save_algorithm

save_algorithm(algorithms[0], "algorithm.json")
algorithm = load_algorithm("algorithm.json")
best, histories = autoopt(
    Mode="solve",
    Problem=problem,
    InstanceSolve=[12],
    Algorithm=algorithm,
    ProbFE=200,
    AlgRuns=1,
    Seed=2026,
    OutputDir="outputs/solve",
)
```

For native CPU execution, add `ComponentBackend="native"` and
`StreamBackend="batch"` to the call that designs or executes the algorithm.
Saved designs preserve their execution contract; load them with the compatible
backend. Python/event and native/batch trajectories need not be identical.

## Paper experiments

See the [experimental settings and results](experiments/) for the BBOB, PBO,
and application studies reported in the paper.

## Paper comparison methods

Sparkle with SMAC3 and ParadisEO with irace configure eoFastGA. The table links
to the upstream sources and the revisions recorded for the paper.

| Method or dependency | Upstream source | Version and revision |
| --- | --- | --- |
| Sparkle | [ADA-research/Sparkle](https://github.com/ADA-research/Sparkle) | 0.9.6 · [`63a6536b9235`](https://github.com/ADA-research/Sparkle/commit/63a6536b9235af00a76a08844ba7ecd621e66e76) |
| SMAC3 (Sparkle configurator) | [automl/SMAC3](https://github.com/automl/SMAC3) | 2.3.1 · [`ce7927d46e75`](https://github.com/automl/SMAC3/commit/ce7927d46e753df55bee1ad2e134235175bbb134) |
| ParadisEO / eoFastGA | [nojhan/paradiseo](https://github.com/nojhan/paradiseo) | [`3259d1b452e4`](https://github.com/nojhan/paradiseo/commit/3259d1b452e4d6625300bea694e933cf12bfffd4) |
| irace (ParadisEO configurator) | [MLopez-Ibanez/irace](https://github.com/MLopez-Ibanez/irace) | 4.4.3 · [`60148ab2aa39`](https://github.com/MLopez-Ibanez/irace/commit/60148ab2aa39e469dc26242f4c30bc84be9d5f39) |
| BIPOP-CMA-ES | [CMA-ES/pycma](https://github.com/CMA-ES/pycma) | `cma==4.4.4` · [`e3afb80a129a`](https://github.com/CMA-ES/pycma/commit/e3afb80a129a9bb25c44b2bc5c275f731fb6dfb2) |
| SHADE | [Ryoji Tanabe's source archive](https://ryojitanabe.github.io/code/SHADE1.1.1_CEC2014_c%2B%2B.zip) | Corrected SHADE 1.1.1 C++ release |

The study used a Python port of the corrected SHADE release with the paper's
common population-size setting. The SHA-256 of the upstream archive is
`12d444a5b37d8e2c0a00514713b4584bd4aa00fa4d154d0227e381f874e13491`.
The benchmark source reference is [IOHexperimenter at `c812d6cc1e04`](https://github.com/IOHprofiler/IOHexperimenter/commit/c812d6cc1e04d338e32cc7c3f6d89298d3a5c323).

The study implemented PSO, GA, ILS, SA, and Sequential Beamforming using the
algorithm references below.

| Method | Algorithm reference |
| --- | --- |
| PSO | [Kennedy and Eberhart (1995)](https://doi.org/10.1109/ICNN.1995.488968) and [Shi and Eberhart (1998)](https://doi.org/10.1109/ICEC.1998.699146) |
| GA | [Holland (1973)](https://doi.org/10.1137/0202009) |
| ILS | [Lourenço, Martin, and Stützle (2003)](https://doi.org/10.1007/0-306-48056-5_11) |
| SA | [Kirkpatrick, Gelatt, and Vecchi (1983)](https://doi.org/10.1126/science.220.4598.671) |
| Sequential Beamforming | [Di et al. (2020)](https://doi.org/10.1109/JSAC.2020.3000813) |

Random Design, random phase selection, and the stacking greedy heuristic are
baselines defined in the study. See Sections III-A, III-C, and III-D of the
supplement for the benchmark and application settings.

## Source layout

| Path | Contents |
| --- | --- |
| `src/autooptlib/` | Public API, graph model, design and solve engines |
| `src/autooptlib/components/` | Reusable operator library and extension contracts |
| `src/autooptlib/runtime/` | Python runtime and optional native C++ source |
| `src/autooptlib/problems/` | Custom-problem interfaces and BBOB/PBO adapters |
| `examples/` | Small runnable usage examples |
| `experiments/` | Paper settings, frozen task panels, and reported results |
| `tests/` | Software regression tests |
| `docs/` | User documentation |

This release contains the AutoOptLib library and its BBOB/PBO integration,
with software documentation, examples, and regression tests.

## Documentation and development

- [Public API](docs/api.md)
- [Graph programming model](docs/graph-programming-model.md)
- [Operator catalogue](docs/component-catalogue.md)
- [Custom problems](docs/custom-problems.md)
- [CPU execution](docs/cpu-execution.md)

```sh
python -m pip install -e '.[test]'
python -m pytest
```

Version 3 uses a single `autooptlib` namespace. Import problem helpers from
`autooptlib` or `autooptlib.problems`; the former top-level `problems`, `methods`
and `comparisons` packages are no longer installed. Use `Algorithm`, `AlgFile`
or a built-in `AlgName` to solve, and Search to design.

Licensed under [Apache License 2.0](LICENSE). The native source retains the
[NumPy license notice](src/autooptlib/runtime/_native/NUMPY_LICENSE.txt) required
for its reused numerical routines.
