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
| `unde.core` | `Model` base: `initial_state` and `simulate` are required; `fit`, `intervene` and `analytic` are optional and declared through `capabilities`. Models with no substrate kinds are population-level and take no substrate. `@implements("PM-xxx", engine="Ex")` checks the ID, engine, capabilities and substrate kinds against the workbook at import. `as_generator`/`spawn` handle RNG. `events.EventHistory` holds marked event times; `kernels` provides normalised memory kernels (exponential, power-law). |
| `unde.engines` | `e1_discrete` (Gillespie, synchronous and asynchronous stepping; transitions spontaneous, linear in neighbour counts, or any function of them; random-sequential Monte Carlo where per-update probability = rate; exact birth–death stationary laws and exit probabilities), `e2_monotone` (frontier expansion for edge-trial and threshold rules), `e3_linear` (iterate, solve, `expm_multiply` propagation (real or complex), stationary distribution, vectorised sampling of Markov-chain paths), `e4_ode` (`solve_ivp` integration with events, map iteration, fixed points with Jacobian eigenvalues, map Lyapunov exponents, Itô SDEs by Euler–Maruyama or Milstein), `e5_point` (Ogata thinning, log-likelihood, time-rescaling and maximum likelihood for any `IntensityRule`, plus the generic `LinearExcitation` rule; and `event_queue`, an exact event-driven simulator for pulse-coupled units with per-arc delays, same-instant cascades, Poisson input and snapshots). Engines contain no model-specific logic. |
| `unde.models` | Model implementations. They build the engine's rule or operator and contain no numerical-method code. |

## Implemented models

| ID | Model | Engine | Standard form / source | Capabilities |
|---|---|---|---|---|
| PM-001 | SI | E1 | Pastor-Satorras et al. 2015 (10.1103/revmodphys.87.925) | analytic: logistic mean field, exact complete-graph takeover time |
| PM-002 | SIS | E1 | Markovian network SIS, Pastor-Satorras et al. 2015 (10.1103/revmodphys.87.925) | analytic: NIMFA threshold, homogeneous mean field |
| PM-003 | SIR | E1 | Kermack–McKendrick 1927 (10.1098/rspa.1927.0118), constant-rate Markovian form | analytic: R0, final size (Lambert W) |
| PM-004 | SIRS | E1 | Pastor-Satorras et al. 2015 | analytic: endemic state, mean-field ODE (on E4) |
| PM-005 | SEIR | E1 | Pastor-Satorras et al. 2015 | analytic: R0, final size, early growth rate, mean-field ODE (on E4) |
| PM-006 | SEIRS | E1 | Pastor-Satorras et al. 2015 | analytic: R0, endemic state, mean-field ODE (on E4) |
| PM-008 | Maki–Thompson rumour | E1 | Maki–Thompson 1973; on networks Moreno et al. 2004 (10.1103/physreve.69.066130); undirected graphs | analytic: mean-field final ignorant fraction (Lambert W) |
| PM-015 | Independent Cascade | E2 | Goldenberg et al. 2001 (10.1023/a:1011122126881); Kempe et al. 2003 | live-edge coupling |
| PM-019 | Linear Threshold | E2 | Kempe et al. 2003 (10.1145/956750.956769); workbook cites Granovetter 1978 (10.1086/226707) | |
| PM-020 | Watts Cascade | E2 | Watts 2002 (10.1073/pnas.082090499) | analytic: cascade condition, global-cascade probability |
| PM-024 | Bass diffusion | E4 | Bass 1969 (10.1287/mnsc.15.5.215); population-level | analytic: exact N(t) from any N0, peak time, peak rate |
| PM-026 | Gompertz | E4 | `a·exp(-b·e^(-ct))`, Winsor 1932 (10.1073/pnas.18.1.1); workbook cites Gompertz 1825 (10.1098/rstl.1825.0026) | analytic: exact curve, inflection |
| PM-027 | Random walk | E3 | Masuda et al. 2017 (10.1016/j.physrep.2017.07.007); weighted, optional laziness, absorbing dangling nodes | analytic: exact distribution, stationary law, Kac return times, hitting times |
| PM-028 | Continuous-time random walk | E3 | Montroll–Weiss 1965 (10.1063/1.1704269); any `scipy.stats` waiting time | analytic: exact distribution and jump-count law for exponential/gamma waiting |
| PM-029 | Random Walk with Restart | E3 | Tong et al. 2006 (10.1109/icdm.2006.70) | analytic: stationary scores |
| PM-031 | Graph Laplacian diffusion | E3 | Masuda et al. 2017 (10.1016/j.physrep.2017.07.007) | analytic: stationary state |
| PM-092 | Leontief input–output | E3 | Leontief 1936 (10.2307/1927837); supplier → buyer arcs | analytic: output, Leontief inverse, output multipliers |
| PM-110 | Signed consensus | E3 | Altafini 2013 (10.1109/tac.2012.2224251) | analytic: structural-balance gauge, bipartite-consensus limit |
| PM-139 | Inoperability input–output | E3 | Haimes–Jiang 2001 (10.1061/(asce)1076-0342(2001)7:1(1)); built from a Leontief economy | analytic: inoperability |
| PM-147 | Insulated heat diffusion | E3 | Vandin–Upfal–Raphael 2011 (10.1089/cmb.2010.0265), the HotNet influence | analytic: equilibrium, influence matrix `γ(L+γI)^-1` |
| PM-148 | Continuous-time quantum walk | E3 (complex) | Mülken–Blumen 2011 (10.1016/j.physrep.2011.01.002); `H = L` or `A` | analytic: transition probabilities, long-time average, complete-graph return probability |
| PM-166 | Maximal entropy random walk | E3 | Burda et al. 2009 (10.1103/physrevlett.102.160602) | analytic: exact distribution, stationary `ψ²`, entropy rate `ln λ` |
| PM-167 | Non-backtracking random walk | E3 | Alon et al. 2007 (10.1142/s0219199707002551); chain on arcs, back-steps only at dead ends | analytic: arc and node stationary laws, Ihara–Bass spectrum on regular graphs |
| PM-204 | Extreme events of random walkers | E3 | Kishore–Santhanam–Amritkar 2011 (10.1103/physrevlett.106.188701) | analytic: binomial load moments, thresholds, extreme-event probabilities |
| PM-169 | Communicability | E3 | Estrada–Hatano 2008 (10.1103/physreve.77.036111) | analytic: matrix `expm(βA)`, subgraph centrality, complete-graph closed form |
| PM-030 | Lévy random walk | E3 | Riascos–Mateos 2012 (10.1103/physreve.86.056110); hops `∝ d^-α` | analytic: as random walk, closed-form stationary law |
| PM-033 | Fractional diffusion | E3 | Riascos–Mateos 2014 (10.1103/physreve.90.032809); dense eigendecomposition | analytic: `L^g`, fractional degree, fractional walk matrix, stationary state |
| PM-034 | Advection–diffusion | E3 | Chapman–Mesbahi 2011 (10.1109/cdc.2011.6161471) | analytic: stationary state |
| PM-045 | Voter (node or link update) | E1 | Holley–Liggett 1975 (10.1214/aop/1176996306) | analytic: consensus probability (martingale weights), exact complete-graph consensus time |
| PM-046 | DeGroot | E3 | DeGroot 1974 (10.1080/01621459.1974.10480137) | analytic: influence vector, consensus |
| PM-051 | Ising / Glauber dynamics | E1 | Glauber 1963 (10.1063/1.1703954); continuous time or heat-bath sweeps, signed couplings | analytic: energy, exact Boltzmann law (N ≤ 20), Glauber's exact ring magnetisation |
| PM-047 | Friedkin–Johnsen | E3 | Friedkin–Johnsen 1990 (10.1080/0022250x.1990.9990069) | analytic: equilibrium |
| PM-108 | Majority-vote with noise | E1 (sequential MC by default) | de Oliveira 1992 (10.1007/bf01060069); weighted majority, ties 1/2 | analytic: exact complete-graph stationary law, mean-field order `1 − 2q` |
| PM-114 | Logit response | E1 (sequential by default) | Blume 1993 (10.1006/game.1993.1023); any n×n payoff matrix, β = ∞ is best response | analytic: potential of the game, exact Gibbs stationary law |
| PM-174 | Zealot voter | E1 | Mobilia 2003 (10.1103/physrevlett.91.028701); zealots of either opinion, node or link update | analytic: exact stationary and time-dependent mean opinions (E3), exact complete-graph stationary law |
| PM-177 | Potts | E1 | Wu 1982 (10.1103/revmodphys.54.235); heat bath, continuous time or sweeps | analytic: energy, exact Boltzmann law |
| PM-105 | q-voter (with noise) | E1 (sequential MC by default) | Castellano, Muñoz, Pastor-Satorras 2009 (10.1103/physreve.80.041129); neighbours drawn with repetition | analytic: mean-field drift, critical noise `(q-1)/(2^q-2)`, exact complete-graph exit probability |
| PM-109 | Noisy voter | E1 | Kirman 1993 (10.2307/2118498); workbook cites arXiv:2507.11521 | analytic: exact relaxation of `π·x`, exact complete-graph stationary law |
| PM-058 | Kuramoto | E4 | Kuramoto 1975 (10.1007/BFb0013365), phase lag from Sakaguchi–Kuramoto 1986; workbook cites the Acebrón et al. 2005 review | analytic: critical coupling, steady r from the self-consistency equation |
| PM-060 | Coupled map lattice | E4 | Kaneko 1984 (10.1143/ptp.72.480), on a graph with in-neighbour averaging | analytic: transverse exponents of synchrony |
| PM-062 | Pulse-coupled oscillators | E5 (event queue) | Mirollo–Strogatz 1990 (10.1137/0150098) | analytic: two-oscillator firing map |
| PM-071 | Leaky integrate-and-fire network | E5 (event queue) | Brunel 2000 (10.1023/a:1008925309027), delta synapses, delays, refractoriness, Poisson input | analytic: ISI, subthreshold moments (Campbell) |
| PM-094 | Hawkes process | E5 | Hawkes 1971 (10.1093/biomet/58.1.83); one stream per node, `K = alpha A^T` | analytic: branching ratio, stationary rate, exact expected intensity/count (exp. kernel); fit: MLE |
| PM-117 | Swing equation (second-order Kuramoto) | E4 | Filatrella et al. 2008 (10.1140/epjb/e2008-00098-8) | analytic: synchronous state and its eigenvalues; Kuramoto limit |
| PM-217 | Active rotators (noisy; noisy Kuramoto at a = 0) | E4 (SDE) | Shinomoto–Kuramoto 1986 (10.1143/ptp.75.1105) | analytic: noise-free period, exact noisy mean frequency (tilted potential), noisy-Kuramoto `K_c = 2D` and order parameter (Sakaguchi 1988) |
| PM-146 | HawkesN (SIR-Hawkes) | E5 | Rizoiu et al. 2018 (10.1145/3178876.3186108); population-level | analytic: SIR parameters, final size; fit: MLE |

Kernels are normalised to
integrate to 1, so `alpha` (or `kappa`) is the branching ratio. Hawkes'
original `a·exp(-b·u)` kernel corresponds to `alpha = a/b` with
`ExponentialKernel(b)`.

`unde.core.implemented_ids()` returns this list from code. The workbook's
Status column has not been edited.

## Verification

Each model is tested against a known result, not only for running without error:
- **SI:** the expected complete-graph takeover time is exact. Infection times match first-passage percolation with Exp(βA) arc lengths, compared in distribution.
- **SIRS:** endemic prevalence matches the mean-field `i*` (measured at N = 250 to 2000; no systematic bias). The mean field has the SIS and SIR limits.
- **SEIR:** the final size equals Kermack–McKendrick. The early growth rate is the root of `(r+σ)(r+γ) = σβk`, and the latent stage is exactly exponential.
- **Voter:** for both update rules, consensus probabilities match `π·x0` (degree-weighted or uniform) on undirected and weighted directed graphs. The complete-graph consensus time is exact, and a node that listens to no one decides the outcome.
- **Friedkin–Johnsen:** converges to `(I-ΛW)^-1(I-Λ)u`.
- **SEIRS:** the endemic state balances all four flows, and the mean field reaches it. With fast σ it gives SIRS; with ω = 0, SEIR (same seeded path). The time-averaged prevalence on K₅₀₀ matches `i*`.
- **Maki–Thompson:** the λ = α mean field gives Sudbury's 0.2032. Complete-graph final sizes match the mean field for λ/α = 1 and 2; that test rejects a 10% error in λ/α. Only the initiating spreader stifles.
- **Ising/Glauber:** rates are `1/(1+e^{2sH/T})`, and `T = 0` is the step rule. In both continuous time and heat-bath sweeps, the stationary law on a frustrated 5-node graph with field equals the exact Boltzmann law: per configuration, and in mean energy and magnetisation; in continuous time, mean energy rejects a 10% error in T. On a ring, magnetisation decays as Glauber's exact `m0·e^{-(1-tanh 2J/T)t}`.
- **Noisy voter:** `E[π·x(t)]` relaxes exactly as `1/2 + (π·x0 − 1/2)e^{-2at}` (node and link update). The complete-graph stationary law matches the exact birth–death law.
- **Zealot voter:** in both update rules, mean opinions at every node of a weighted digraph match the exact E3 propagation, and they converge to the harmonic stationary means (linear along a path). The complete-graph stationary law is exact, and its mean is `Z1/(Z0+Z1)`.
- **Majority vote:** flip probabilities are `1−q`, `q` and `1/2`. The complete-graph stationary law is exact and rejects a 10% error in q; the large-N mode sits at `|m| = 1 − 2q`.
- **Potts:** the stationary law on a weighted graph with a triangle is Boltzmann, in both continuous time and sweeps; mean energy rejects a 10% error in T. q = 2 equals Ising with coupling J/2 (hazards and law), and T = 0 picks uniformly among the most common neighbour states.
- **Logit response:** choice probabilities are the logit of payoffs, and the potential decomposition holds (rock–paper–scissors is rejected). Stationary laws for a 2×2 and a 3×3 potential game equal Blume's Gibbs law; the 2×2 check rejects a 10% error in β.
- **q-voter:** flip probability `f^q + ε(1 − f^q − g^q)`. Complete-graph exit probabilities are exact, and so is `k/N` at q = 1. The mean field changes stability at `ε_c`.
- **SIS/SIR:** mean prevalence on a complete graph converges to the mean-field ODE as N grows. SIR's final size matches the Kermack–McKendrick equation within sampling error, and the seed's escape probability is exact.
- **IC:** with p=1 it activates exactly the reachable set; with p=0, only the seeds.
- **LT:** thresholds above 1 never spread, and activation probabilities on a path are exactly wᵈ.
- **Watts:** final sets match a brute-force reference, and the frequency of global cascades matches the generating-function prediction.
- **RWR:** matches the closed form `(I-(1-r)P)^-1`.
- **Laplacian diffusion:** conserves mass, converges to the uniform state, and matches the spectral solution.
- **DeGroot:** converges to the left-eigenvector consensus.
- **Random walk:** sampled walkers follow the exact distribution `(Pᵀ)ᵗx0`, on a weighted digraph with laziness. Stationary law `deg/2m`, Kac return times, and hitting times by Monte Carlo.
- **MERW:** every path of equal length between two nodes has probability `ψ_j/(λᵗψ_i)` (enumerated). Entropy rate equals `ln λ` and exceeds the simple walk's; the walk localises on the clique, and samples follow `ψ²`.
- **Non-backtracking walk:** sampled paths backtrack only at the dead end. The transition spectrum matches Ihara–Bass on a 3-regular graph, and the second eigenvalue modulus is below the simple walk's. Arc law is uniform; node law `deg/2m` (also sampled).
- **Communicability:** equals the series `Σ βᵏAᵏ/k!` and the complete-graph closed form. `simulate` gives the rows.
- **Signed consensus:** a balanced graph reaches `(σ·x0/n)σ` while conserving `σ·x`; an unbalanced one decays to 0.
- **Insulated heat diffusion:** the transient is exact (`x* + e^{-Mt}(x0 − x*)`). Influence columns are the absorption law of a killed walk (Monte Carlo), and on a regular graph it equals RWR with restart `γ/(k+γ)`.
- **Advection–diffusion:** pure advection is the diffusion-form Laplacian. On a directed cycle it is an exact Poisson rotation. Mass is conserved, and circulations have a uniform stationary state for every D.
- **Fractional diffusion:** g = 1 equals Laplacian diffusion. `L^g` couples every pair on a path, has zero row sums and the exact ring fractional degree; the fractional walk is stochastic.
- **Quantum walk:** evolution is unitary and matches the spectral form. The complete-graph return probability is exact, and long-time averages match the eigenspace formula.
- **Lévy walk:** α → ∞ gives the simple walk, α = 0 uniform hops, hop ratios `(d_ij/d_ik)^-α`. Samples follow the closed-form stationary law, and long-range hops shorten hitting times.
- **CTRW:** exponential waiting equals `expm(t(Pᵀ − I))`. With gamma waiting, sampled positions and jump counts match the exact law; changing the shape to 2.2 at the same mean is rejected.
- **Extreme events:** load moments and the binomial tail. The extreme-event frequency per node matches it; a 10% error in p is rejected.
- **Leontief / IIM:** output equals the Leontief inverse times demand and satisfies `x = Ax + d`. Multiplier rounds are Neumann partial sums, unproductive economies are rejected, and the inoperability solution and iteration agree.

- **Hawkes:**
  - the exact finite-time expected count, the stationary rates `(I-K)^-1 mu`, and the count variance `mu/(1-n)^3` from Hawkes' spectrum
  - time-rescaling KS tests for both kernels, a likelihood that matches a brute-force O(N²) evaluation, and maximum-likelihood fits that recover the true parameters within 4 standard errors (univariate, power-law and network)
- **HawkesN:** respects its population bound, passes the time-rescaling test, and its fit recovers κ and θ.
- **Bass:** matches its closed form from any start, reaches the logistic limit at first order in p, and peaks at `ln(q/p)/(p+q)`. Exact individual-level simulation (E1 Gillespie, hazard `p + qF`) converges to the Bass curve.
- **Gompertz:** matches its closed form, with the inflection at `a/e`.
- **Kuramoto:**
  - the coupling sum matches a brute-force evaluation
  - two oscillators lock iff `|Δω| ≤ K cos α`, with the Sakaguchi frequency shift, and the beat period `2π/√(Δω² − K²cos²α)` holds when they don't
  - the Lorentzian closed forms hold (Ott–Antonsen)
  - Gaussian populations reach the self-consistent steady r within 0.01 (measured ~1e-3) and stay incoherent below `K_c`
- **Swing equation:** the two-node synchronous state `sin φ = P/K` has the exact eigenvalues, and a ring relaxes to the computed locked state.
- **SDE engine:** Ornstein–Uhlenbeck moments match the Euler–Maruyama recursion exactly and converge to the continuum. On geometric Brownian motion, measured strong orders are 0.49 (Euler–Maruyama) and 0.99 (Milstein).
- **Active rotators:** the uncoupled noisy mean frequency matches the exact tilted-potential formula in the excitable, oscillatory and saddle-node regimes; a 5% error in `a` would be off by 17–29 SE. With `a = 0`, the order parameter matches Sakaguchi's `r = I1(Kr/D)/I0(Kr/D)` (0.8316 vs 0.8315).
- **Pulse-coupled oscillators:** uncoupled units fire on schedule. Two oscillators follow the Mirollo–Strogatz firing map `h` to 1e-12 until absorption, then fire together with period 1, and an all-to-all concave network synchronises.
- **LIF:**
  - the constant-drive ISI is exact; delays and refractory loss are timed exactly
  - subthreshold Poisson-driven moments match Campbell's theorem, with the variance's standard error computed from the exact fourth cumulant
  - with `v_reset = 0` and `t_ref = 0`, an all-to-all LIF network reproduces, spike for spike to 1e-9, Mirollo–Strogatz oscillators with Peskin's phase curve
- **Coupled map lattice:** reproduces Kaneko's ring form. On a ring of 4 with a=2, synchrony is stable exactly for 1/2 < ε < 3/4, and the tangent-vector exponent matches the analytic transverse exponent.

`tests/test_relations.py` adds cross-checks from the Relations tab, each first confirming the relation is listed in the workbook:
- IC = bond-percolation cluster (coupled exactly, and in distribution by full enumeration)
- LT = live-edge triggering model (exact enumeration)
- Watts = LT with 1/k weights
- Friedkin–Johnsen with susceptibility 1 = DeGroot, and its equilibrium → DeGroot consensus at first order as susceptibility → 1
- DeGroot step = Euler step of Laplacian diffusion (first-order convergence)
- RWR with r→0 = random-walk stationary distribution
- Laplacian diffusion = continuous-time random walk (Monte Carlo)
- Hawkes thinning = the Hawkes–Oakes branching cluster construction (PM-084)
- HawkesN → Hawkes as N→∞ (pathwise likelihood at rate 1/N, and cascade sizes)
- HawkesN = SIR averaged over recoveries, with matching final sizes and mean-field trajectories against PM-003
- swing equation → Kuramoto as inertia → 0 (first-order convergence)
- noisy voter with zero noise = voter (identical hazards and seeded paths); q-voter with q = 1, ε = 0 = node-update voter
- random walk with restart → the RandomWalk model's stationary law as r → 0, at first order in r, on a weighted digraph
- Laplacian diffusion with equal out-strengths = the discrete walk after a Poisson(st) number of steps (exact)
- signed consensus with non-negative weights = consensus-convention Laplacian diffusion
- IIM inoperability = Leontief output loss divided by planned output
- logit response on the coordination game `U = J s_a s_b` (plus a field, on a regular graph) = Glauber dynamics (identical hazards)

## Not built yet (deliberately)

- Engines E6–E13: branching, load redistribution, flow optimisation, queueing, structural, fixed-point clearing, agent simulation and network equation solvers.
- The other E5 models (marked, spatiotemporal, nonlinear Hawkes, ETAS, and so on). PM-121 Izhikevich is filed under E5 but has no closed-form time to threshold, so it does not fit `event_queue` as is. Inhibitory same-instant cascades are processed in firing order, so their outcome can depend on that order.
- E4: delays, and the other 49 E4 models. PM-112 (stochastic) needs temporal/adaptive substrates.
- The other 187 registry models, including the remaining wave-1 models on E1/E2/E3 (Axelrod, Hopfield, Kinouchi–Copelli, forest fire, elementary CA, production networks, and so on).
- PM-106 Sznajd and PM-107 majority rule: an agreeing pair or a group changes several nodes at once, which E1 can't express (like Daley–Kendall).
- PM-009 SIHR rumour: the exact transitions of Zhao et al. 2012 (ignorant-to-stifler route, hibernator rates) still need checking against the paper.
- PM-007 Daley–Kendall: a spreader pair stifles both members at once, a pair transition that E1's one-node-at-a-time transitions can't express.
- Temporal, multilayer, higher-order and adaptive substrates. The interface allows for them (time-parameterised accessors and per-model `substrate_kinds`), but none is implemented.
- The `intervene` capability (no model declares it yet). `fit` exists for PM-094 and PM-146 only.
- Loading the Aliases, Methods, Problems, Families-detail, Reclassified and Dashboard tabs into the library. They are reference only for now; the Families, Engines and Dropdown options tabs are used for validation.
