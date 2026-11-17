# Conceptual Framework: Direct Conflict-Resolution RL for CEVS

CSC689 thesis blueprint. Type: **experimental evaluation framework** (technical
study, algorithm → cost / runtime under controlled conditions). A TAM/UTAUT/TOE
adoption model is deliberately not used: there are no human beliefs, intentions
or organisations in this study (course slides 9, 10, 30, 46).

## 1. Research gap and question

**Gap.** Cluster Editing with Vertex Splitting (CEVS) is solved in practice by
hand-designed heuristics such as GHCEVS. RL has been used to *improve* a
heuristic's output, but it is unclear whether an agent that starts from the raw
graph and chooses add / delete / split operations itself can match or beat the
heuristic. (The earlier GHCEVS-initialised project, `../ghcevs_improvement/`, cannot
answer this because it inherits GHCEVS's starting solution.)

**RQ.** Starting from the original graph, can an RL policy that chooses
conflict-resolution operations produce lower-cost CEVS solutions than GHCEVS,
and which graph conditions and design choices explain when it does?

**Core rationale.** The cost of a solution is the number of unit-cost
operations, `k = #adds + #deletes + #splits`. A policy trained to maximise
return `-k` optimises the CEVS objective exactly (gamma = 1). Whether it beats a
heuristic depends on the *conditions* (graph structure, size, budget) and on
the *learned decision mix* (which operation, which conflict).

## 2. Constructs, variables, unit of analysis

**Unit of analysis:** one test graph (instance). Every method is run on the same
graph, so comparisons are **paired by graph**. Random seeds are experimental
factors, not extra observations.

| Role | Variable | Operational definition |
|---|---|---|
| Independent (condition) | Graph family | Generator: e.g. planted-cluster, ER, BA, WS, LFR (as implemented) |
| Independent (condition) | Graph size / density / noise level | `n`, edge density, fraction of perturbed edges |
| Independent (condition) | Compute budget | Operation limit; wall-clock limit |
| Independent (treatment) | Solver | Learned policy vs GHCEVS (vs ablated policies) |
| Independent (design) | Policy design choice | GNN encoder, action features, epsilon schedule, split-partition rule (deterministic in v1) |
| Mediator (mechanism) | Operation mix | Counts of split / add / delete in the final solution |
| Mediator (mechanism) | Conflict-selection quality | Share of chosen actions that reduce conflict triples; conflicts remaining per step |
| Moderator | Graph family and size | Changes the strength/direction of the solver → cost effect |
| Dependent (primary) | Solution cost `k` | Total operations to reach a cluster graph (validated by replay) |
| Dependent | Relative gap | `(k_solver - k_best_known) / k_best_known`; vs exact optimum where an exact solver finishes |
| Dependent | Success rate | Fraction of episodes ending conflict-free before the safety limit |
| Dependent | Runtime | Wall-clock seconds per instance |
| Control | Train/val/test split | Disjoint graphs; same test graphs for every solver |
| Control | Seeds, hardware, budget | Fixed and reported; same budget for both solvers |
| Control (validity) | Environment correctness | Passes replay and cost-integrity checks before any learning claim |

## 3. Diagram

```mermaid
flowchart LR
    C[Graph conditions<br/>family, size, density, noise] --> S
    B[Budget<br/>ops / wall-clock] --> S
    D[Policy design<br/>GNN, features, epsilon, split rule] --> S
    S[Solver<br/>learned policy vs GHCEVS] --> M1[Operation mix<br/>split / add / delete]
    S --> M2[Conflict-selection quality]
    M1 --> K[Solution cost k<br/>gap, success rate]
    M2 --> K
    S --> R[Runtime]
    C -. moderates .-> S
    V[Controls: disjoint splits, seeds,<br/>replay-validated environment] -.-> K
```

Arrows are hypotheses about mechanisms, not proof of causality. Because the
solver and conditions are **manipulated** in controlled runs, the solver → cost
arrow is experimentally identified; the mediator arrows (operation mix,
conflict-selection quality) are **observational** (measured, not manipulated).

## 4. Hypotheses and operational definitions

Population/setting: synthetic graphs from the listed generators within the
tested size range, plus any benchmark graphs added later. Claims do not extend
to other sizes, families or problems (e.g. 2-club, split-only) without testing.

- **H0 (validity).** The environment charges exactly one per action, only
  applies legal transitions, preserves split origins, and terminates in cluster
  graphs; replay reproduces the terminal graph. *Evidence:* test suite passes.
  This gates all other hypotheses.
- **H1.** Under an equal operation budget, the learned policy's mean cost is
  lower than GHCEVS's on held-out graphs. *Test:* paired comparison per graph
  (paired t-test or Wilcoxon signed-rank), effect size and bootstrap CI.
- **H2.** The advantage (or deficit) in H1 depends on graph family and size
  (moderation). *Test:* solver × family and solver × size interaction, reported
  per stratum, pre-specified.
- **H3.** The learned policy uses a different operation mix than GHCEVS
  (in particular more/less splitting), and this mix partly accounts for the cost
  difference (mediation). *Test:* compare split/add/delete shares; estimate the
  indirect effect with uncertainty intervals. Observational only.
- **H4.** Under an equal wall-clock budget, the cost ranking may differ from
  H1 because of per-step inference overhead. *Test:* repeat H1 at matched
  wall-clock; report runtime separately (non-directional).
- **H5.** Where an exact solver finishes, the policy's gap to optimum is
  smaller than GHCEVS's. *Test:* paired gap comparison on those instances only.
- **H6 (ablation).** Removing the GNN embedding, the graph-level context, or
  budget features increases mean cost. *Test:* ablated policies vs full policy,
  same seeds and graphs.

Every hypothesis is confirmatory unless marked; any extra analysis is labelled
exploratory.

## 5. Study design, analysis, limitations

**Design.** Controlled computational experiment. Train on fresh graphs from the
generators; validate for model selection; test on disjoint held-out graphs.
Each test graph is solved independently by GHCEVS and by the learned policy,
each from the original graph, with several training seeds for the policy.

**Measures.** Cost, relative gap, success rate, runtime, operation counts,
distance to optimum (where available).

**Analysis.** Paired per-graph comparisons; mean and median difference with
bootstrap CIs; per-family/size strata; seed variability reported (mean ± std
across training seeds); multiple comparisons noted.

**Limitations.**
- Results are conditional on the tested generators and sizes; no claim of
  transfer to other problems.
- The v1 split partition is deterministic, so the claim is about *which*
  operation to apply, not about learning partitions.
- Mediation (H3) is observational; it indicates mechanism, not proof.
- Wall-clock results depend on hardware and implementation quality.
- Policy cost is not shown to be optimal; exact comparison only on small
  instances where an exact solver finishes.

## Optional second diagram: system architecture

The RL pipeline (graph → candidate enumeration → GNN scoring → action → next
state) is a *system architecture*, not the conceptual framework above (slide 29).
Include it separately if the thesis needs it; it answers "how is it built", not
"what explains the result".
