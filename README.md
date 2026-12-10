# Universal-Network-Dynamics-Engine

`unde` is a Python library for simulating propagation dynamics on networks.
The specification is the workbook **`Propagation model registry.xlsx`** (233
models, 13 engines). The workbook is the single source of truth for model
metadata: the library reads it at import time and never modifies it.

## Install

Requires Python 3.11+.

```bash
pip install -e ".[test]"      # numpy, scipy, networkx, pandas, openpyxl (+ pytest)
pytest                        # full suite
pytest -m "not slow"          # skip the larger statistical tests
```

The library finds the workbook through the `UNDE_REGISTRY_PATH` environment
variable. If that is unset, it searches upward from the package directory and
then from the current directory. If it can't find the file, it raises an
error rather than falling back to anything.

## Usage

```python
import networkx as nx
from unde.registry import get
from unde.substrates import StaticGraph
from unde.models import SIR

g = StaticGraph.from_networkx(nx.erdos_renyi_graph(2000, 0.005, seed=1))
sir = SIR(g, beta=0.3, gamma=1.0)                  # bound to PM-003 on engine E1
res = sir.simulate(sir.initial_state(count=10, rng=1), rng=2)
print(get("PM-003").source, res["R"][-1] / g.n_nodes, res.meta["stop_reason"])
```

Every stochastic call takes `rng=` as a seed or a `numpy.random.Generator`.
Passing `None` raises an error, so every run can be reproduced.

## Layout

| Package | Contents |
|---|---|
| `unde.registry` | Workbook loader: one frozen `ModelRecord` dataclass per row. Provides `get`, `filter(engine=, family=, wave=, status=, substrate=)`, and the Relations tab as `relations_graph()` (a `networkx.MultiDiGraph`). Every malformed row is reported in a single `RegistryError`. |
| `unde.substrates` | `Substrate` interface (each accessor takes an optional time `t`) and `StaticGraph`, a weighted directed graph stored as scipy CSR with `A[i, j]` = weight of `i -> j`. `operators` builds Laplacians and row-normalised matrices. |
| `unde.core` | `Model` base: `initial_state` and `simulate` are required; `fit`, `intervene` and `analytic` are optional and declared through `capabilities`. `@implements("PM-xxx", engine="Ex")` checks the ID, engine, capabilities and substrate kinds against the workbook at import. `as_generator`/`spawn` handle RNG. |
| `unde.engines` | `e1_discrete` (Gillespie, synchronous and asynchronous stepping), `e2_monotone` (frontier expansion for edge-trial and threshold rules), `e3_linear` (iterate, solve, `expm_multiply` propagation, stationary distribution). Engines contain no model-specific logic. |
| `unde.models` | Model implementations. They build the engine's rule or operator and contain no numerical-method code. |

## Implemented models (build wave 1)

| ID | Model | Engine | Standard form / source | Capabilities |
|---|---|---|---|---|
| PM-002 | SIS | E1 | Markovian network SIS, Pastor-Satorras et al. 2015 (10.1103/revmodphys.87.925) | analytic: NIMFA threshold, homogeneous mean field |
| PM-003 | SIR | E1 | Kermack–McKendrick 1927 (10.1098/rspa.1927.0118), constant-rate Markovian form | analytic: R0, final size (Lambert W) |
| PM-015 | Independent Cascade | E2 | Goldenberg et al. 2001 (10.1023/a:1011122126881); Kempe et al. 2003 | live-edge coupling |
| PM-019 | Linear Threshold | E2 | Kempe et al. 2003 (10.1145/956750.956769); workbook cites Granovetter 1978 (10.1086/226707) | |
| PM-020 | Watts Cascade | E2 | Watts 2002 (10.1073/pnas.082090499) | analytic: cascade condition, global-cascade probability |
| PM-029 | Random Walk with Restart | E3 | Tong et al. 2006 (10.1109/icdm.2006.70) | analytic: stationary scores |
| PM-031 | Graph Laplacian diffusion | E3 | Masuda et al. 2017 (10.1016/j.physrep.2017.07.007) | analytic: stationary state |
| PM-046 | DeGroot | E3 | DeGroot 1974 (10.1080/01621459.1974.10480137) | analytic: influence vector, consensus |

`unde.core.implemented_ids()` returns this list from code. The workbook's
Status column has not been edited.

## Verification

Each model is tested against a known result, not only for running without error:
- **SIS/SIR:** mean prevalence on a complete graph converges to the mean-field ODE as N grows. SIR's final size matches the Kermack–McKendrick equation within sampling error, and the seed's escape probability is exact.
- **IC:** with p=1 it activates exactly the reachable set; with p=0, only the seeds.
- **LT:** thresholds above 1 never spread, and activation probabilities on a path are exactly wᵈ.
- **Watts:** final sets match a brute-force reference, and the frequency of global cascades matches the generating-function prediction.
- **RWR:** matches the closed form `(I-(1-r)P)^-1`.
- **Laplacian diffusion:** conserves mass, converges to the uniform state, and matches the spectral solution.
- **DeGroot:** converges to the left-eigenvector consensus.

`tests/test_relations.py` adds cross-checks from the Relations tab, each first confirming the relation is listed in the workbook:
- IC = bond-percolation cluster (coupled exactly, and in distribution by full enumeration)
- LT = live-edge triggering model (exact enumeration)
- Watts = LT with 1/k weights
- DeGroot step = Euler step of Laplacian diffusion (first-order convergence)
- RWR with r→0 = random-walk stationary distribution
- Laplacian diffusion = continuous-time random walk (Monte Carlo)

## Not built yet (deliberately)

- Engines E4–E13: ODE/maps, point processes, branching, load redistribution, flow optimisation, queueing, structural, fixed-point clearing, agent simulation and network equation solvers.
- The other 225 registry models, including the other wave-1 models on E1/E2/E3 (SI, SIRS, SEIR, voter, Ising/Glauber, Friedkin–Johnsen, and so on).
- Temporal, multilayer, higher-order and adaptive substrates. The interface allows for them (time-parameterised accessors and per-model `substrate_kinds`), but none is implemented.
- The `fit` and `intervene` capabilities. The hooks exist but no model declares them yet.
- Loading the Aliases, Methods, Problems, Families-detail, Reclassified and Dashboard tabs into the library. They are reference only for now; the Families, Engines and Dropdown options tabs are used for validation.
