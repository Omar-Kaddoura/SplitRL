# Interpretation decisions

Each entry: what the paper leaves open, what we chose, and why.
Tags `[Dn]` appear in the code.

## GHCEVS (Abu-Khzam et al., AI4I 2021) — `src/heuristics/ghcevs.py`

**D1. Order of conflict triples.** The paper says only "find a conflict
triple". Default: the first triple (u, v, w) with u < w, ordered by center v
and then (u, w) in lexicographic order. That makes runs deterministic. With
`rng=`, a uniformly random triple is picked each step (used for best-of-N in
step 4).

**D2. Polishing formula.** Used as printed, with OR in both rules:
permanent if |N[u]∩N[v]|/|N(u)| ≥ P_Th **or** |N[u]∩N[v]|/|N(v)| ≥ P_Th;
forbidden if either ratio ≤ F_Th. The rules apply to any pair, edge or
non-edge. For an edge, u and v themselves lie in N[u]∩N[v], so the ratio can
exceed 1. P_Th = 0.75 and F_Th = 0.25, as in all of the paper's experiments.

**D3. When labels are computed.** The paper says polishing is "re-checked
after each operation on affected edges". We recompute a pair's label from the
current graph every time it's needed. The result is the same, and labels
can also be revoked.

**D4. Both labels hold.** Because of the OR, a pair can be both permanent and
forbidden. Example: a degree-1 vertex x against any vertex two hops away
gives ratio 1/1 ≥ 0.75 on one side and a small ratio on the other.
Default: **forbidden wins** (`prefer="forb"`). If permanent wins, a pendant
vertex next to a K5 gets pulled into the clique with 4 additions instead of
1 op. On test sets, `prefer="perm"` gave slightly higher k (ER 168.5 vs
167.7; planted 127.7 vs 126.1).

**D5. Pseudocode lines 5–9 and ties.** We read lines 7–9 as "if deleting uv
is cheapest, delete uv; else delete vw", not "delete both". Cost ties are
broken in the pseudocode's order: add uw, then delete uv, then delete vw.

**D6. Cost of adding uw.** The paper says "ops needed to connect the
neighbors of each of u and w". We use the number of non-adjacent pairs {x, y}
with x ∈ N[u], y ∈ N[w], x ≠ y. This includes uw itself, so the minimum
is 1.

**D7. Cost of deleting uv.** The paper says "min ops to disconnect the
common neighbors of u and v from the other elements of N[u] or N[v]". We use
1 + min(e(C, N[u] \ C \ {v}), e(C, N[v] \ C \ {u})), where C = N(u)∩N(v).
In words: all common neighbors go with one endpoint, whichever needs fewer
cuts.

**D8. Labels do not restrict edits (default).** Labels are used only to
detect splitting conflict triples. Otherwise the paper performs "the
lowest-cost edge-editing operation", with no filter. The paper's
preliminaries do define permanent = "cannot be deleted" and forbidden =
"cannot be added", so that reading is available as `respect_labels=True`.
It is much worse: on ER graphs k averaged 220 vs 168 (mean |E| = 176), with
up to 4.8·|E| on dense graphs, which is worse than deleting every edge.
Using it as the baseline would be a strawman.

**D9. Termination (not in the paper).** Taken literally, the greedy loop
can cycle (seen in tests: add 1–11, delete 1–11, …). Rules we added:
- A pair we added may not be deleted, and a pair we deleted may not be
  re-added. The paper itself mentions pairs becoming forbidden after a
  deletion. Locks carry over to split copies: an added edge moves to the copy
  that keeps it, and a deleted pair is locked for both copies.
- If all three edits of a triple are locked: split v if splitting is
  allowed; otherwise delete (the cheaper of uv and vw), ignoring the lock.
  Deleted pairs are never re-added, so without splits the run always
  terminates. Such steps are counted in `Result.info["fallbacks"]`.
- `max_ops` safety cap (10·n² + 10). It was never hit in 1,000+ test runs
  up to n = 60.

**D10. Which endpoint is "u" in a split.** The paper says "w.l.o.g., let u be
the vertex with the largest number of common neighbors with v
(|N(u)∩N(v)| ≥ |N(w)∩N(v)|)". We read this as choosing between the two
endpoints of the triple (ties go to the smaller id). Then N(v1) = N[u]∩N(v)
and N(v2) = N(v) \ N(v1). This always puts u with v1 and w with v2, as the
split definition requires (w ∉ N[u] because uw is a non-edge). Picking u
among *all* neighbors of v could put w on the wrong side. Note: the
CLAUDE.md summary says "neighbor of v with the most common neighbors"; the
paper's formula compares only u and w.

**D11. Split definition.** The paper prints "u ∈ N(v1) and v ∈ N(v2)"; this
is a typo for w ∈ N(v2). Exclusive split: N(v1) and N(v2) partition N(v),
and v1, v2 are not adjacent. One split costs 1 op.

**D12. Copies stay apart (not in the paper).** An add is blocked if it
would make two copies of the same original vertex adjacent or give them a
common neighbor. The split definition requires N[v1]∩N[v2] = ∅, and we keep
that true afterwards. Without this rule, dense ER graphs looped forever
(split v, then re-add the copy, then split again; the graph grew from 18 to
450+ vertices). It also means no final cluster contains the same vertex
twice.

**Polishing does not add edges.** The paper once says "an edge is added
between u and v if they share adequately large number of common neighbors",
but the rule itself only says "Set uv to permanent", and the pseudocode never
adds edges during polishing. So polishing only labels pairs, and costs no
ops.

**Metric.** k = #adds + #deletes + #splits. Every edit found by the
greedy counts, including edits of the same pair made by the D9 fallback.

## Graph generators — `src/generators/`, presets in `configs/generators.json`

**D13. Planted overlapping clusters** (`planted.py`). Shuffle the n vertices
and cut them into clusters with sizes uniform in [smin, smax]; a short last
piece is merged into the previous cluster. A fraction `overlap` of vertices
then join om − 1 extra random clusters. The graph is the union of the
cluster cliques. Noise: each within-cluster edge is deleted with probability
p_del, and each other pair is added with probability p_add. Default preset:
sizes 4–8, 15% of vertices in 2 clusters, p_del = 0.05, p_add = 0.02.

**D14. Upper bound on k (`k_upper`)** (`base.certificate`). We build an
explicit CEVS solution that turns G into the ground truth: undo every noise
flip, then give each vertex in m clusters m − 1 splits. If two vertices
share c ≥ 2 clusters, their single edge must exist c times, so c − 1 adds
are needed. `k_upper` = length of that op list. The list is replayed in
tests and must give exactly the ground-truth clusters, so the bound is
certified. It is an upper bound, not the optimum.
The certificate's splits are not forced to resolve a conflict triple. In
practice they all did: 0 of 1,320 splits over 90 planted/LFR instances
lacked one. Nested clusters (one side of the split would be empty) are
handled by moving one shared neighbor over and re-adding its edge.

**D15. BA / WS / ER** (`random_graphs.py`) follow Li et al. (TNNLS 2025,
Sec. VI-C): BA with 4 edges per new node; WS with 6 nearest neighbors and
rewiring probability 0.2; ER connected, with p = 0.175 / 0.150 / 0.125 for
20 / 40 / 60 nodes. Connectedness is enforced by resampling with seeds
seed·1000 + t. Li et al. use signed edge weights U(−1, 1). Ours are
unweighted, as CEVS requires, so these graphs share only their topology.
No ground truth.

**D16. LFR with overlaps** (`lfr.py`). We use the same code as the
secondary baseline (Abu-Khzam, Isenmann, Thoumi 2024, footnote 1):
eXascaleInfolab/LFR-Benchmark_UndirWeightOvp, pinned at commit 30e3282 and
built with `bash scripts/build_lfr.sh`. It is GPL-2, so it stays in
`third_party/` and is only called as a program. Edge weights are ignored,
with μ_w = μ_t. Preset: average degree 5, max degree 8, μ = 0.1,
communities of 5–9 vertices, 15% of nodes in 2 communities. This was chosen
over (6, 10, 6–10) because the communities are denser (0.55–0.73) and so
closer to cliques. LFR communities are not cliques, so `k_upper` (the cost
of reaching the ground truth) is loose. GHCEVS already beats it at
n = 20–60.

**D17. Seeds.** Each instance is fully determined by (family, n, seed, preset).
LFR gets seed + 1 through its seed file, because it needs a seed > 0. The
paper's own synthetic generator is not described, so we cannot reproduce
its tables.

## Exact solver — `src/exact/`

**D18. What "optimal k" means, and why the formula is exact.** A solution
ends as a family of clusters; vertex v appears in m_v ≥ 1 of them (as m_v
copies), and c_uv = #clusters that contain both u and v. Then

  k = Σ_v (m_v − 1) + Σ_{u<v} |c_uv − e_uv|,   e_uv = [uv ∈ E].

- *Lower bound.* A split moves each edge of v to exactly one copy, so it
  never changes the number of edges between copies of u and copies of v.
  Only an add (+1) or a delete (−1) changes that number. The final cluster
  graph has exactly c_uv such edges, and reaching m_v copies takes
  m_v − 1 splits. So any operation sequence ending in that family costs at
  least k.
- *Achievable.* `certificate()` (D14) builds a legal sequence with exactly
  k ops for any family. Tests replay it and check every split: both sides
  non-empty, and the split separates a conflict pair (strict form).
- WLOG, no cluster holds two copies of the same vertex, no cluster is
  duplicated, and a vertex with other clusters is never also alone. Each of
  these strictly raises k.

**D19. First model: cluster-slot ILP** (`ilp.py`). K = n slots with
membership variables. It is correct, but symmetric and weak: its lower bound
stayed near 2 and it timed out (60 s) on ER graphs with 12 nodes. It is
kept only as an independent cross-check on tiny graphs. K = n slots is an
assumption; no mismatch was seen in validation.

**D20. Main model: cluster-cover ILP** (`cover_ilp.py`). Rewriting D18:

  k = Σ_C |C|(|C|+1)/2 + 2·#(edges in no cluster) − n − |E|.

So we pick candidate clusters (binary x_C) such that every vertex is covered,
and pay 2 for each uncovered edge. Only clusters that can appear in an
optimal solution are listed:
- (b) every v ∈ C has |C| ≤ 2·deg_C(v) + 1. Otherwise removing v from C
  saves |C| and costs at most 2·deg_C(v) + 1, so k strictly drops.
- (a) C is connected (if not, splitting C strictly lowers k). This follows
  from (b), since (b) forces G[C] to have diameter ≤ 2.
The enumeration grows sets from their smallest vertex, uses only vertices
within distance 2, and prunes when some member cannot reach (b). It matches
an exhaustive subset check on 70 random graphs. Solver: SciPy `milp`
(HiGHS), with no extra dependencies.

**D21. Validation.** (1) Every solution is replayed and checked (legal
ops, strict splits, final clusters equal the chosen family). (2)
`experiments/validate_exact.py` covers all 208 graphs with ≤ 6 nodes plus
40 random 7-node graphs. The slot ILP and cover ILP agree on all 248.
Brute-force search over op sequences (plain and strict splits) finished on
227 of them (k ≤ 5; 94 optimal solutions use a split) and agrees on all 227,
with 0 mismatches. The other 21 hit the brute-force budget (150k states or
60 s) and are marked "skipped" in `results/validate_exact.csv`. In every
checked case, strict splits gave the same optimum as loose ones.

**D22. Running experiments gently.** Heavy scripts run at the lowest CPU
priority, with 2 worker processes and per-graph caps (brute force: 150k
states / 60 s; ILP: 300 s). A graph that hits a cap is recorded, not
retried. Rows are appended to the CSV as they finish, so a stopped run
resumes where it left off (`experiments/common.py`). The first validation
run, with 10 workers and no cap, used all 16 GB of RAM and was stopped.

## Non-learned baselines — `src/heuristics/`, `experiments/baselines.py`

**D23. Best-of-N GHCEVS** (`best_of_n.py`). Run 0 is plain GHCEVS; runs
1..N−1 pick a uniformly random conflict triple at each step (D1). We keep the
smallest k. Seeds are fixed, and an optional time budget allows equal-time
comparisons. N = 10 matches RL's H = 10 ensemble; N = 50 is a stronger
version. "ghcevs_re" re-scores GHCEVS's final clusters with the exact cost
formula (D18), which shows how many of its ops were wasted.

**D24. Local search** (`local_search.py`). This is our own design, not from
a paper (no published CEVS local search was found). It works on the cluster
family with the exact cost of D18; a vertex in no cluster counts as a
singleton. Moves: add v to a cluster (a split), remove v from a cluster
(a cluster left with 1 vertex is dissolved), move v between clusters, merge
two touching clusters, and make a pair cluster from an uncovered edge. Each
move's cost change is computed incrementally; tests check it against a full
recomputation over 8k+ random moves. Search: best-improvement per vertex
in random order until no improvement, then a perturbation (3 random
vertices each drop all their clusters or join a neighbor's cluster), then
descend again. We keep the best solution and restart from it if a round
ends worse. Start: GHCEVS's clusters. The output is turned into a legal op
list with `certificate()`.

**D25. Budgets and reproducibility.** Time budgets (1 s, 5 s) are used for
fair equal-time comparisons, but the result then depends on machine speed.
For exact reproducibility use `max_iters` (tested). The time-limited ILP
(`ilp5`) caps the HiGHS time at 5 s; enumerating candidate clusters is not
part of that cap. All runtimes are recorded.

## Large-graph scaling test — `experiments/large_scaling.py`, `configs/large_scaling.json`

**D26. Why and how.** At n = 20-60, local search is within about 0-2% of
optimal and the exact ILP solves everything, so RL has no room there (step 5
question). This test measures that on n = 200, 500, 1,000, 2,000 (5 families,
5 seeds). Presets: BA, WS and LFR keep the same parameters. ER p and planted
p_add are scaled with n so that the average degree (about 8) and the noise
per vertex (about 1.2 random neighbors) match n = 60; otherwise large ER and
planted graphs would be much denser. Methods per graph: GHCEVS, best-of-10
(capped at 60 s), one local-search run of 60 s (best k also recorded at 1 s
and 10 s), and the cover ILP with a 30 min limit (best k and lower bound).
Gaps are measured against the ILP lower bound, which equals the optimum when
the ILP finishes. The run is designed for the server (RUN_ON_SERVER.md) and is
resumable; a graph that fails is recorded with its error, not retried.

**D27. LFR can hang; graphs are machine-dependent.** On WSL/Ubuntu the LFR
program looped forever on a 20-node preset that works on macOS. The same seed
can take a different path on another compiler or platform, and LFR is known
to loop when its constraints are hard to meet at small N. The wrapper
therefore stops each attempt after 20 s and retries with the next seed of a
fixed list (seed + 1, then 1,000,003·(seed + 1) + t, t = 1..4), and stores the
LFR seed actually used in `params["lfr_seed"]`. stdin is closed so LFR can
never wait for input. Consequence: LFR graphs from the Mac and from the
GPU PC may differ. Within one experiment, all methods always run on the same
generated graphs, so comparisons stay fair. For the final paper, generate the
datasets once on one machine and save them.

**D28. Patched LFR build.** The real cause of the WSL hang: four LFR
functions are declared `int` but have no `return` (undefined behavior).
GCC -O3 on Linux compiled this into an endless loop at the end of every run;
clang on macOS did not. `scripts/build_lfr.sh` now runs `scripts/patch_lfr.py`,
which adds `return 0;` to those four functions (print.cpp: 2, histograms.cpp:
2) before building. On macOS the patched build gives identical graphs (12/12
checked), so earlier results are unaffected. D27's timeout/retry stays as a
safety net.

## 2-club heuristic (2CCEDVS) — `src/heuristics/twoclub.py`

Reimplemented from Abu-Khzam, Isenmann, Thoumi (arXiv:2412.02704, Sec. 3,
Algorithm 2); no code was published and the authors were not contacted.
Problem: reach a disjoint union of 2-clubs with the fewest edge deletions +
vertex splits (no additions).

**D29. 2-club = induced diameter ≤ 2.** The paper says "any two vertices
within distance s"; we use the standard definition (distance measured inside
the group), which is what a disjoint union of 2-clubs requires.

**D30. Random walk.** H_v = closed 2-neighbourhood of v (current graph), edges
weight 1 both ways, plus an arc u → v for each u at distance 2, weighted by
u's neighbours outside N2[v]. "Multiply the 8th power of the transition matrix
by e_v" is read as the distribution of an 8-step walk started at v
(p = e_vᵀ P⁸); vertices are ranked by it, ties by smaller id. numpy 2.0 on
Apple Accelerate emits false overflow warnings for this product at ≥ 32
vertices; the results were checked against a pure-Python product on 4,075
walks and match, so warnings are silenced only there and the result is
asserted to be a probability distribution.

**D31. Prefix choice.** All prefixes of the ranking that are 2-clubs are
scored: (#members with an outside neighbour) / |X| (one deletion if one
outside edge, else one split). Ties go to the **larger** prefix.

**D32. Degenerate singleton.** The prefix {v} is skipped when v has ≥ 2
neighbours: the paper's rule would "split" v into an isolated copy and a copy
with all neighbours, which costs 1 and changes nothing.

**D33. Seeds.** Unassigned vertex of minimum degree (ties: smaller id) and of
maximum degree (ties: smaller id); degrees in the current graph. If both are
the same vertex, one seed. Between seeds, strict "<" keeps the first, as in
the pseudocode.

**D34. Fallback and termination.** If no prefix qualifies (not seen in tests),
use {v, lowest-degree neighbour}. Each round removes ≥ 1 edge or ≥ 1 isolated
vertex from the unassigned graph, so the loop terminates. The outside copy of
a split vertex stays unassigned. Algorithm 1 (2CCED, no splitting) is not
implemented: as printed its loop never ends, and it is not needed.

## Lower bounds for dense graphs — `src/exact/lower_bounds.py`

**D35. Column-generation LP bound.** The exact cover ILP fails on dense graphs
because listing candidate clusters explodes (e.g. 60 nodes at 30% density).
We solve the LP relaxation of the same cover model over *all* vertex sets by
column generation: a master LP over the clusters found so far, plus a pricing
step that finds the cluster with the most positive reduced value.
- Pricing: fast local search (add/remove a vertex) from every vertex and the
  recent columns, then an exact MILP. The MILP is pruned safely: in a best
  cluster of size s ≥ 2, every member u has μ_u + Σ_{e∋u} π_e ≥ s ≥ 2 (else
  removing u is better), so other vertices are dropped and s ≤ max of that
  value. Tested against brute force over all subsets (40 random cases).
- Bound valid at every iteration: max of a Lagrangian bound
  (Σμ + Σπ − δ·(n + UB), using |S| ≤ n + #splits ≤ n + UB) and a Farley bound
  (Σμ + Σπ)/(1 + δ), where δ is the MILP's *upper* bound on the pricing
  optimum. So a time-limited run still returns a proven bound.
- Wentges dual smoothing (α = 0.7, reset to 0 after a mis-pricing) fixes the
  degeneracy that stalled convergence on dense planted graphs.
- Results: on all 10 sparse preset graphs (n = 20, 40) the bound equals the
  optimum (LP relaxation is tight). On the hardest one (planted, n = 40) it
  reaches the optimum, 31, in ≤ 180 s. Never above the optimum in 25 random
  small graphs.

## Dense headroom test (Phase 1) — `experiments/dense_headroom.py`

**D36. Instances and procedure.** Dense presets (`configs/dense.json`, n = 40,
60, 100, seeds 0–2): planted overlapping groups of 8–20 vertices (25% of
vertices in two groups, 10% of in-group edges deleted, 5% random edges
added), ER with p = 0.3 and 0.5, and dense overlapping LFR (average degree
15, communities 12–25). Densities 15–51%. Real graphs: the PACE 2021 Cluster
Editing exact-track instances with n ≤ 100 (47 graphs, median density 0.40),
fetched at a pinned commit by `scripts/get_pace2021.sh` (data stays out of
git). Per graph: GHCEVS; local search for 120 s (best k also recorded at 1,
10, 60 s) plus 2 more seeds, giving the best-known value; an exact cover-ILP
attempt (300 s, at most 3M candidate-search steps); and the column-generation
lower bound of D35 (900 s). The headline number is the gap between local
search (60 s) and the proven lower bound. The decision rule from the plan:
if local search is within about 1% of the bound on (almost) all dense graphs,
RL has little room and the plan is reconsidered before building RL.

**D37. Faster pricing (fix for a weak bound).** The first dense run (81/83
graphs, 2026-10-02) gave proven bounds near 0 on most dense graphs, even when
the LP value equalled the best-known k (e.g. planted n = 40: LP 79, best 79,
proven 0 after 900 s and only 30 iterations). Cause: the pricing MILP used one
variable per vertex pair (n²/2), which is large and has a weak LP relaxation
on dense graphs, so each round was slow and its upper bound δ stayed large;
both the Lagrangian and the Farley bound depend on δ. Fix: the cluster cost
w = s(s+1)/2 depends only on the size s = Σ y_v, so it is written exactly
with one variable P and the tangent lines P ≥ j·s − j(j−1)/2 (j = 1..cap),
which are tight at every integer s. The model shrinks from n + |E| + n²/2 to
n + |E| + 1 variables; only y is integer. The brute-force pricing test checks
it. All results of the first dense run are superseded.

**D38. Time-limited exact solutions.** When the cover ILP stops on its time
limit, its incumbent may pay 2 for an edge that is in fact covered, and may
contain a duplicate or redundant single-vertex cluster. Such a solution is
cleaned (which only lowers its cost) and scored with the true cost formula;
equality with the solver objective is required only when the solver proves
optimality. (This assertion failed on PACE exact009 in the first run.)

**D39. Memory.** The exact attempt in the headroom test can list millions of
candidate clusters on dense graphs (up to 7 GB per worker, and the Linux
out-of-memory killer stopped the first run at 81/83). It now gives up beyond
200,000 candidates; any exact-solver error is recorded instead of failing the
graph; each graph runs in a fresh process (Pool maxtasksperchild = 1) so memory
is returned; the peak memory of every graph is recorded; default 2 workers.

## RL environment (Phase 2, checkpoint M0) — `src/rl/`

**D40. The game (Version A).** Improvement game in the style of ECO-DQN
(Barrett et al. 2020). Start: GHCEVS's clusters. Each step the agent picks
one vertex; the rule then applies that vertex's best move (add/split, move,
remove, merge, or pair with an uncovered neighbour; the local-search move
set), even if it is uphill, so the agent can leave local optima. Reward =
(best cost so far − new cost)/n when a new best is reached, else 0, so the
rewards of an episode add up to (start − best)/n. Episode length T = 2n.
Observation: 8 features per vertex (degree, #clusters, best gain overall and
per move type, cost contribution, steps since last chosen; gains are cost
changes divided by 1 + degree, clipped to ±5), two edge sets (original edges
and same-cluster links, for the bilevel network), a mask of vertices with at
least one move, and 3 global features. Costs come from a problem plug-in
(CEVS first, using the incremental ClusterState of the local search). The
reported result is the best family of the episode, cleaned (duplicate and
redundant single-vertex clusters removed, which can only lower the cost) and
turned into a legal op list. Comparison players in the same game: random
vertex, and greedy (largest gain, 5-step tabu) = the unguided search. Speed
is not optimised yet (all vertex moves are recomputed every step);
`experiments/env_speed.py` measures it.

**D41. M1: first learning test.** Network (`src/rl/model.py`): plain PyTorch
(no PyTorch Geometric; message passing with index_add, enough for these graph
sizes and avoids a hard install). Input layer, 2 message-passing rounds over
two edge types (original edges and same-cluster links, each averaged
separately), 64 hidden units, dueling head Q = V + A − mean(A over vertices
with a move), vertices without a move masked. Learning (`src/rl/dqn.py`):
3-step returns, γ = 0.95, double DQN target, Huber loss, AdamW (lr 3e-4),
gradient clipping 10, hard target update every 1,000 learning steps, replay
memory 50,000, batch 64 transitions, one learning step per round of 16
parallel games, exploration 0.3 → 0.05 over the first half of the time budget
(Li et al.'s range). M1 setup (`configs/rl_m1.json`): tiny graphs (10–15
nodes, half ER p ∈ [0.3, 0.6], half small planted groups), episodes start
from singletons (every vertex alone) so there is something to learn,
episode length 3n, 30 minutes. Validation: 60 fixed graphs with exact
optimum; measured: gap to optimum, share solved optimally, steps until the
optimum is first reached. Pass: the learned player reaches the optimum more
often and in fewer steps than random. M1 is only a sanity check of the
learning machinery, not a result: the target graphs are dense ones without
a known optimum (M2, M3).

**D42. M2 (go/no-go) setup.** Training (`experiments/train_rl.py`,
`configs/rl_m2.json`): fresh dense graphs with 20–40 nodes (half ER with
p ∈ [0.3, 0.5], half planted overlapping groups of 5–14 vertices, 25% of
vertices in two groups, 10% of in-group edges deleted, 5% random edges),
games start from GHCEVS's clusters, 2n steps per game, 3 hours, other
settings as D41 (replay 100,000, warm-up 5,000). Every 10 minutes the learned
player (no exploration) plays 40 fixed validation graphs and is compared with
the greedy player at the same number of steps; a snapshot is saved each time,
the last 10 form the H = 10 ensemble, and the best-validation snapshot is
best.pt (selection uses validation graphs only, never test graphs).
Evaluation (`experiments/eval_m2.py`): separate test graphs: dense ER 30% and
50% and planted groups at 20/30/40 nodes, 10 seeds each (90 graphs), plus
unseen types: dense LFR at 40 nodes (10) and the PACE 2021 graphs with 20–40
nodes. Methods: equal steps (one game of 2n steps from GHCEVS: learned H = 1
and H = 10, greedy H = 1 and H = 10 seeds, random H = 10) and equal time (1 s
and 5 s: learned and greedy play repeated games from the best family found,
the learned player uses 5% exploration after its first game so repeated games
differ; our iterated local search; best-of-N GHCEVS). Reference: best answer
found by any method on that graph. Statistics: wins/ties/losses and a Wilcoxon
signed-rank test for learned vs greedy (H = 1, H = 10, each time budget) and
learned vs local search (each time budget). Equal time compares a GPU network
with CPU search; the number of steps each player managed in the budget is
recorded.

**D43. M2 result and reading.** (`results/m2_eval.csv`, 115 test graphs.)
Mean % above the best answer found by any method: learned H = 1 3.29 vs
greedy H = 1 3.01 (27/54/34 wins/ties/losses, p = 0.68: no difference);
learned H = 10 1.33 vs greedy H = 10 1.76 (30/73/12, p = 0.0003); at 5 s,
learned 0.76 vs greedy 0.82 (p = 0.28) and vs our iterated local search 1.74
(p = 7e-5); at 1 s, learned 2.22 vs greedy 1.69 (p = 0.09). The learned
player makes about 3× fewer steps per second (152 vs 454 in 1 s). Reading:
the go/no-go is not cleanly passed. One learned player equals greedy; the
ensemble win may come from variety (10 different networks vs one greedy rule
with 10 tie-breaking seeds) rather than learning; the win over local search
belongs to the game framework (greedy also beats it), not to RL. Next
(decided 2026-10-06): (1) fairness check D44; (2) Version B (the agent also
picks the move); (3) speed (fewer network calls, faster move computation).

**D44. Fairness check of the M2 ensemble.** (`experiments/eval_fair.py`.)
Same 115 test graphs, one game of 2n steps from GHCEVS per player, four
teams of 10 players, best answer of the team counts: learned_h10 (the 10
snapshots, as in M2), learned_eps10 (best.pt played 10 times with 5% random
vertices), greedy_h10 (10 tie-breaking seeds, as in M2), greedy_div10 (10
different greedy players: (tabu, random-vertex rate) = (1,0), (3,0), (5,0),
(8,0), (12,0), (3,.05), (5,.05), (8,.05), (5,.1), (8,.1)). GreedyPolicy got
an `eps` option for this; with eps = 0 it plays exactly as before. Also fixed:
tabu = 0 kept the whole list (`list[-0:]`); M2 always used tabu = 5, so M2
results are unaffected. Key test: learned_h10 vs greedy_div10 (Wilcoxon).
If learned still wins clearly, the ensemble gain is learning; if diverse
greedy catches up, it was variety. Either way Version B follows.

**D45. Fairness check result.** (`results/m2_fair.csv`, 115 graphs, 0 errors.)
Mean % above the best of the four teams: learned_h10 0.32, learned_eps10
0.64, greedy_div10 0.64, greedy_h10 0.73. learned_h10 beats the diverse greedy
team (34/67/14, p = 0.0009); diverse greedy is not better than greedy seeds
(p = 0.22); one network with 5% noise only ties diverse greedy (p = 0.80).
Largest gains on ER 50% (0.65 vs 1.71) and dense LFR (0.32 vs 0.86); on PACE
greedy is slightly better (0.15 vs 0.37). Reading: the ensemble win is not
just variety: the 10 snapshots learned different, useful ways to choose
vertices, which random variety does not reproduce. But a single learned
player still only ties greedy, and at equal time the learned player is 3x
slower. Next: Version B (Step 2), then speed (Step 3).

**D46. Version B: the agent picks the vertex AND the move type.** Five move
types (the same move set as before): add/split (v joins another cluster;
a split if v is already in one), move (v from A to B), remove (v leaves a
cluster), merge (one of v's clusters with a touching cluster), new (v pairs
with an uncovered neighbour). Action = v * 5 + type; the rule applies v's
best move of that type, even uphill. So the agent decides e.g. to split
where greedy would edit, which is the central choice in vertex splitting.
Chosen over picking the exact target cluster (variable-size action set,
needs cluster embeddings) to keep the network and the action count small
(5n). Observation: 10 vertex features (best gain of each of the 5 types
instead of Version A's 3; 'new' was merged into 'add' in A); mask per
(vertex, type). Network: same GNN, advantage head with 5 outputs per vertex,
dueling mean over valid actions. Version A behaves exactly as before
(`mode="vertex"` default; M2 checkpoints load unchanged). Training and test
setup identical to M2 (`configs/rl_m2b.json`: same graphs, 3 h, same
validation and test sets); greedy, random, local search and best-of-N are the
same baselines. Compared with Version A by `experiments/compare_runs.py`
(Wilcoxon on the same 115 test graphs). Pass: a single Version B player beats
greedy at equal steps (the thing Version A did not do).

Smoke-test fix (2026-10-06): the first Version B smoke test showed "loss nan"
(only because learning had not started: 3,648 steps < 5,000 warm-up) and
almost no training (a validation check took > 1 min, and the next check was
timed from its start, so checks ran back to back). Now the next check is
timed from the end of the previous one, the log says "warm-up" instead of
nan, and `--warmup` can be lowered for smoke tests. Learning itself was
unchanged. M2 (Version A) used 10-minute checks, so it was not affected.

**D47. Version B result.** (`results/m2b_eval.csv`, `m2b_curve.csv`, same 115
test graphs as M2, 3 h training.) Overall a single Version B player still ties
greedy (33/43/39, p = 0.95); the B ensemble no longer beats the greedy
ensemble (25/66/24, p = 0.32; Version A's did, p = 0.0003); at equal time B
loses to greedy (12/49/54 at 5 s; 3.5x fewer steps per second). By family,
single player vs greedy at equal steps: ER 50% B wins 20/6 (p = 0.003; A was
14/12, p = 0.12); ER 30% 10/15, LFR 2/8, PACE 1/9, planted 0/1. Reading: B
beats greedy exactly where greedy is weakest (dense random graphs, the most
headroom) and loses where greedy is already near the best answer. Training
curve: B started far worse (-9.6% vs greedy at 10 min, A -1.0%) and was still
improving at the end (best check was the last one, +0.04%), so 3 h may be too
short for 5x more actions. Step 2 does not pass its criterion overall.

**D48. Overnight follow-up to D47** (`scripts/overnight_m2b.sh`, resumable).
(1) Bigger graphs (`experiments/eval_large.py`, `configs/rl_large.json`): the
trained agents m2 (A) and m2b (B), no new training, on ER 50% graphs with
60/80/100 nodes and ER 30% with 60/100 (10 seeds, 200-209; training used
20-40 nodes). Equal steps (one game of 2n steps from GHCEVS): greedy H = 1,
greedy 10 seeds, diverse greedy team (D44), each agent H = 1 and H = 10.
Question: does the learned player win more often as graphs grow and greedy
gets weaker? (2) Version B trained 5 h longer (8 h total) on a copy
(m2b_long), because its curve was still rising at 3 h; exploration stays at
0.05 (`--eps-decay-minutes 90`, as in the first 3 h); the replay memory is
not saved, so it refills (5,000 steps) after the restart. Then evaluated on
the same 115 M2 test graphs and compared with m2b (3 h) and m2 (Version A).

**D49. Overnight results (D48).** (1) Bigger graphs (`results/large_eval.csv`,
50 graphs: ER 50% n = 60/80/100, ER 30% n = 60/100, 10 each; agents trained
on 20-40 nodes only; equal steps). Single player vs greedy: Version A 38/3/9
(p = 3e-5), Version B 32/0/18 (p = 0.04); teams of 10 vs the diverse greedy
team: A 39/1/10 (p = 1e-4), B 43/0/7 (p = 7e-7; B team 0.10-0.51% above best
vs diverse greedy 0.67-2.05%). On 20-40 nodes the single players only tied
greedy, so the RL advantage grows with graph size. Not monotonic: the
single B player loses at n = 100 (3/7 on both densities); A still wins there
on ER 50% (8/2). Time per game (2n steps): greedy 4.4 s, A 5.7 s, B 4.8 s,
so at 60-100 nodes the network costs only 1.1-1.3x (3.5x at 20-40 nodes,
where game moves are cheap). Equal-time comparison on these sizes not yet
run. (2) Version B trained 8 h (`m2b_long`, 115 M2 test graphs): single
player now beats greedy (30/61/24, p = 0.04; 3 h: p = 0.95); team beats the
greedy team (32/68/15, p = 0.0004); better than B at 3 h on team and time
budgets (p = 0.0002, 3e-6); at equal time still behind greedy (1 s: 17/41,
p = 0.02; 5 s: 21/38, p = 0.08) but beats our local search at 5 s (p = 0.007).
Versus Version A: single player and team no significant difference; A better
at 5 s (p = 0.016). Validation curve (40 graphs) was flat and noisy from 3 h
to 8 h (-1.9% to +0.3% vs greedy), so best.pt selection is noisy.

**D50. M3 setup: generalisation at equal time** (`experiments/eval_m3.py`,
`configs/rl_m3.json`). No new training. Agents: A = m2 (Version A, 3 h),
B = m2b_long (Version B, 8 h); both trained on 20-40 nodes. Test graphs, all
bigger than training or of unseen type, new seeds (300+): ER 50% and 30% at
60/80/100 nodes (15 each), dense LFR at 60/100 (10 each), planted at 60/100
(5 each), and all 31 PACE 2021 graphs with 41-100 nodes; 151 graphs,
interleaved so a partial run covers every group. Equal steps: greedy, A and B
single players (one game of 2n steps). Equal time: budgets scale with size,
0.1 n and 0.3 n seconds (10 s and 30 s at 100 nodes) so that several games
fit; repeated games from the best answer so far. Greedy = the 10 different
greedy players taking turns (D44), A/B = their 10 snapshots taking turns
(first 10 games plain, then 5% random vertices), plus our iterated local
search and best-of-N GHCEVS, all from GHCEVS's clusters. Reference: best
answer of any method. Statistics: wins/ties/losses and Wilcoxon per group
and overall; games played per budget recorded. Pass: A or B beats greedy
and local search at equal time on the 60-100-node graphs.

**D51. M3 result** (`results/m3_eval.csv`, 151 graphs, 0 errors). Equal time,
0.3 n seconds (30 s at 100 nodes), mean % above the best answer: Version A
team 0.44, greedy team 1.68, our local search 3.86, best-of-N GHCEVS 79.75,
GHCEVS 95.93. A vs greedy 90/26/35 (p = 7e-10), A vs local search 113/22/16
(p = 2e-18); at 0.1 n: A vs greedy 80/20/51 (p = 2e-4), vs local search
85/18/48 (p = 8e-4). On the 90 ER graphs at 0.3 n: A beats greedy 77/12 and
local search 86/4 (A 0.04-0.46% vs greedy 1.7-3.6%). Equal steps, single
player A vs greedy 72/18/61 (p = 0.009). Where A does not win: the real PACE
graphs (at 0.3 n vs greedy 4/7/20; A 1.4-1.5% vs greedy 0.3%; vs local
search no significant difference), single player on LFR; planted graphs are
all ties. Version B (m2b_long) does not generalise to these sizes: it loses
to greedy at equal steps (31/19/101) and equal time (27/19/105 at 0.3 n).
Reading: M3 passes for Version A on synthetic dense graphs (the agent picks
where to act, trained on 20-40 nodes, wins on 60-100 at equal time against
every baseline); open weaknesses: real PACE graphs and Version B.

## PACE follow-up: wider training mix — `experiments/eval_pace.py`, `configs/rl_pace_*.json`

**D52. Setup (decided 2026-10-20, before any run; no results yet).**
Question: does the M3 PACE weakness (D51) come from the training mix (ER +
planted only)? Test: retrain Version A with the original mix ('orig') and
with a wider mix ('wide'), all else equal, and compare on held-out PACE graphs.

*What M3 already shows (existing data, not a new result).* On the 31 PACE
graphs at 0.3 n s, A's team played fewer games than the greedy team (6.9 vs
11.9; synthetic 4.4 vs 6.5), and on some graphs it stayed near its one-game
value (exact025: A 386, greedy team 354). So part of the weakness may be the
search (speed, too little variety), not the training data. This experiment
tests only the training-data explanation.

*Split* (`configs/pace_split.json`, checked by `experiments/pace_preflight.py`
and `tests/test_pace_mix.py`). The proposed split was checked against the
data and the M3 results and kept: train exact002-013 (12 graphs, n 20-40),
validation exact014-016 (3 graphs, n = 40), test exact017-047 (31 graphs,
n 50-100). Why it fits: the test part is exactly M3's PACE group (n 41-100), so
the result speaks directly to the M3 weakness; train/val have the training
sizes (20-40); exact001 (n = 10) is too small and left out. Caveats: (1) all
46 graphs come from one PACE source (`action_seq`), so the test measures
transfer to bigger graphs of a seen source, not to an unseen graph type;
(2) the 3 validation graphs are too few to select snapshots on their own (see
below); (3) M2 used exact002-016 as its "unseen PACE" test, so M2's PACE
numbers are not "unseen" for the wide arm; (4) the test graphs were looked at
once (M3, which raised this question). From now on they are used only by
`eval_pace.py`, with the setup frozen here. If the setup has to change after
the test results are seen, the sealed reserve exact051-056 (same source,
n = 120, never evaluated) becomes the test.

*Arms* (`configs/rl_pace_orig.json`, `configs/rl_pace_wide.json`; identical
except name and train_graphs, checked by a test). orig = the M2 mix. wide =
ER, planted, BA (m 4-10), WS (k 6-16, p 0.1-0.3), dense LFR (the M3
lfr_dense settings at n = 40, known to generate), and the 12 PACE training
graphs with randomly permuted vertex ids; one sixth of the games each. BA/WS
ranges give densities similar to the PACE graphs (about 0.3-0.7). Hyper-
parameters as M2 (D41/D42), Version A.

*Equal budget.* M2's budget was 3 h wall-clock (1.26 M game steps). Wall-clock
is unfair here (LFR is slower to generate; two runs may share the GPU), so
both arms get a fixed 1.2 M game steps (`env_steps`), a check every 80,000
steps (15 checks; the last 10 snapshots are the team) and exploration
0.3 -> 0.05 over the first 600,000 steps. One learning step per 16 game steps,
so equal steps also means equal learning steps. M2 configs keep the old
wall-clock behaviour, and the M2 mix draws exactly the same graphs as before
(test).

*Validation* (same for every run: `val_seed` 52000): 40 synthetic graphs
drawn from all five synthetic kinds (no PACE training graphs), plus the 3
PACE validation graphs, logged separately in the curve. best.pt = best mean
over all 43 graphs. It affects only the single player (h1); the team (the
primary measure) uses the last 10 snapshots, with no selection.

*Seeds.* Training seeds 0, 1, 2 for both arms (same seed = same network
start). Stage 1 = seed 0 only and is labelled EXPLORATORY; stage 2 adds seeds
1 and 2 and re-evaluates all six agents in one run (main result). GPU
training is not bit-for-bit repeatable even with fixed seeds, and a resumed
run refills its replay memory; both are reported if they happen.

*Evaluation* (`experiments/eval_pace.py`, `configs/rl_pace_eval.json`). The
31 PACE test graphs first, then a non-regression check on 30 synthetic M3
graphs (ER 50/30% n 60/80/100, dense LFR and planted n 60/100, seeds
300-302). Per graph the M3 routine (D50): equal steps (single players) and
equal time 0.3 n s (greedy team of 10 different players, each agent's
10-snapshot team, our local search, best-of-N GHCEVS), all from GHCEVS; m2
(the M3 agent) as a reference only (trained with the old wall-clock budget
and validation). Runs alone on the PC (time budgets are wall-clock).
Reference: best answer of any method in that run, so gaps are not comparable
with M3's numbers; only comparisons inside one run are. Only agents that
finished their full budget are evaluated.

*Primary endpoint* (fixed now): PACE test, equal time, mean over seeds of
% above best per graph, wide vs orig, Wilcoxon signed-rank over the 31
graphs. Secondary: each arm vs the greedy team and vs local search on PACE;
single players (equal steps); per-seed wide vs orig (is the direction the
same for every seed?); synthetic non-regression (descriptive; 30 graphs).
Claim "the wider mix fixes the PACE weakness" only if wide beats orig on the
primary endpoint with all three seeds pointing the same way, and wide is
not clearly worse than the greedy team on PACE.

**D53. PACE follow-up result** (`results/pace_mix_eval.csv`, `results/pace_mix_summary.csv`;
stage 2, seeds 0-2, 61 graphs, 0 errors; run 2026-10-20/21). Equal time
0.3 n s, mean over seeds of % above best. PACE test (31 graphs): greedy team
0.70, wide 0.93, orig 1.21, local search 2.21, m2 1.85. Primary endpoint wide
vs orig 17/4/10, p = 0.14 (not significant). Per seed: s0 18/8/5 (p = 0.002)
and s2 14/11/6 (p = 0.006) favour wide, s1 6/7/18 favours orig, so the
directions differ. Wide vs greedy team 10/6/15 (p = 0.25, not clearly worse);
orig vs greedy team 5/6/20 (p = 0.002). Both arms beat local search on PACE
(wide 20/5/6, p = 0.001). Single players (equal steps), PACE: wide 2.53 vs
orig 3.68 (21/2/8, p = 0.0004); wide ties greedy (15/2/14), orig loses
(5/2/24, p = 0.015). Synthetic (30 graphs), equal time: wide 1.11, orig 1.58,
greedy team 2.41 (wide vs orig 19/6/5, p = 0.003; wide vs greedy 17/8/5,
p = 0.0008); m2 0.78 (one seed, old budget), so seed-to-seed spread is about
as large as the effect of the mix. Games in the budget: greedy team 11.8 per
PACE graph vs 6.3 for a learned team (synthetic 7.8 vs 5.0).
Reading: by the D52 rule the claim "the wider mix fixes the PACE weakness"
is NOT supported (primary endpoint not significant, seeds disagree). The
wider mix is still kept as the default training mix from now on: better
single players everywhere, better synthetic results, no cost. The main
remaining gap is speed (about 1.9x fewer games than greedy on PACE), which
is Step 3. The 31 PACE test graphs have now been looked at twice (M3, D53);
the next PACE claim uses the sealed reserve exact051-056 (D52).

## Step 3: speed — `experiments/step_profile.py`

**D54. Setup (decided 2026-10-21, before any run).** Goal: the learned team
should play about as many games as the greedy team in the same wall-clock
time, with no loss of quality per game. Measure first, then fix the
biggest part.
*Profile* (`experiments/step_profile.py`, `results/step_profile.csv`): one
game of 2n steps from GHCEVS on fresh synthetic graphs (ER 30%/50%, BA, WS;
n = 50 and 100; seeds 900+; no PACE test or reserve graphs), agent
pace_wide_s0 (best.pt). Per step it records the game's time (all vertex
moves, features, the rest) and the player's time (Version A network:
building the batch, forward pass, argmax). Players: greedy; learned on the
GPU (current setting); learned on the CPU with 1 and 4 threads; learned with
`reuse` = 2, 4, 8 (one network call ranks the vertices, the next reuse - 1
steps take the next-ranked vertices that still have a move). Reported:
ms per step, steps per second relative to greedy, and k after the game
(equal steps, one game, so quality is only a rough check).
*Options* (`LearnedPolicy(reuse=...)`, `Agent.rank`; default reuse = 1 is
exactly the old player, checked by a test). Batching the 10 team players into
one GPU call is left out for now: the team plays its games one after another
from the best answer so far (D50), and the profile first has to show that
the network, not the game, is the slow part.
*Next* (after the profile): pick the setting(s), check quality at equal steps
and equal time on synthetic graphs, then the PACE reserve test.

**D55. Profile result and the CPU-inference test** (`results/step_profile.csv`,
16 synthetic graphs, n 50/100; setup decided 2026-10-21 before the runs below).
*Profile.* A game step costs 5-45 ms (all vertex moves and the features, about
half each; the same for every player). The learned player's network adds a
nearly fixed ~4 ms per step on the GPU (start-up cost of each call: building
the batch ~1.5 ms, forward ~2.3 ms) but only 0.6-1.5 ms on the CPU with one
thread, with identical choices (same k on all 16 graphs). Four CPU threads are
slower than one. reuse = 2/4/8 cuts network time but changes the choices and
quality is mixed (e.g. ER 50% n = 50: 423 vs 412), so it is dropped. Timing
noise between identical runs is about 10-20%. Why PACE suffers most: PACE game
steps are cheap (about 4 ms at n = 50, from the D53 game counts), so the GPU's
4 ms doubles the step time; D53 games ratio greedy/learned was 1.2-2.7 per
PACE graph. Team batching is not needed once the network is ~5-15% of a step.
*Change.* Evaluation runs the learned player on the CPU with one thread
(training stays on the GPU). Same networks, same choices, only faster.
*Test* (`experiments/eval_speed.py`, `configs/rl_speed_eval.json`; wide-arm
agents pace_wide_s0-2, since wide is the default mix, D53; 'wcpu' = CPU,
'wgpu' = GPU, the old setting):
1. Speed gate (games only; PACE train + val graphs exact002-016, n 20-40;
   0.3 n s): steps played by each CPU team / steps of the greedy team, mean
   over graphs and seeds, must be >= 0.8. If not, stop; the reserve is not opened.
2. PRIMARY: the sealed PACE reserve exact051-056 (6 graphs, never evaluated),
   the M3 routine at 0.1 n and 0.3 n s, wcpu and wgpu teams for seeds 0-2,
   greedy team, local search, best-of-N. Endpoint: 0.3 n s, seed-mean % above
   best, wcpu vs greedy team. Claim "RL ties greedy on real graphs" if the
   wcpu mean gap <= the greedy team's and wins >= losses; "beats" only if also
   Wilcoxon p < 0.05 (with 6 graphs this needs 6/0, so a tie is the realistic
   pass). Secondary: wcpu vs wgpu (effect of speed alone), vs local search,
   per seed, 0.1 n.
3. SECONDARY: the 31 PACE test graphs again with CPU agents (0.3 n s), labelled
   as seen twice before (M3, D53); more graphs, so a better estimate, but not
   a clean test.
Decision: pass on 2 (and 3 not clearly worse) -> CEVS Phase 2 done, go to
Phase 3. Fail -> rethink (next lever would be a faster game for every
player: incremental moves and features).

**D56. CEVS (Phase 2) closed for now; method frozen (decided 2026-10-21).**
The speed gate of D55 failed (`results/speed_speed.csv`, 15 PACE train/val
graphs, 0.3 n s: CPU teams played 0.65 of the greedy team's steps, GPU 0.37;
gate 0.8), so the PACE reserve stays sealed. The extra time per step grew with
n (n = 20: +2 ms, n = 40: +7 ms over greedy's 3 / 16 ms), more than the
profile's network time; the cause (network vs. costlier game states) is not
diagnosed. Decision with the user: the research claim is ACCURACY (better
decisions than greedy; best answers where the exact solver fails), not speed
parity, so the speed work stops here. Frozen CEVS method: Version A, wide
training mix (D53), CPU inference with 1 thread for evaluation (D55).
Evidence so far: equal steps RL > greedy on synthetic and bigger graphs
(D45, D49, D53), tie on PACE; equal time RL > greedy, local search, GHCEVS on
dense graphs beyond the exact solver (D51). To do in Phase 4 (final
evaluation, one clean run after Phase 3, since Phase 3 touches the shared
core): (1) distance from optimal on dense graphs (long local search and/or
the ILP's bound under a time limit); (2) honest PACE reporting (tie at equal
steps, greedy better at equal time; the reserve exact051-056 still unused);
(3) fixed protocol, several seeds, H = 1 and H = 10, equal steps and equal
time incl. longer budgets.

## Phase 3: 2-club with splitting — `src/rl/twoclub.py`

**D57. The 2-club plug-in (P3-M0 setup, decided 2026-10-21).** Problem as in
D29-D34 (disjoint 2-clubs, edge deletions + vertex splits, no additions).
*Solution = clusters + edge owners.* After the splits there is one copy of v
per cluster containing v; an edge uv can stay on only one pair of copies, so
every kept edge has an owner cluster containing both ends. A cluster is
valid iff it is a 2-club on the edges it owns (so a pair shared by two
clusters is fine as long as each cluster is a 2-club without the other's
edges). Cost k = sum_v (max(m_v, 1) - 1) + #edges without an owner = length of
the certificate (delete unowned edges, then m_v - 1 splits per vertex, each
copy taking the edges owned by its cluster); checked by replay in the tests.
*Invariant.* An edge whose ends share a cluster always has an owner (claiming
an edge only shortens distances, so it never breaks a cluster). When v leaves
a cluster, its freed edges go to another shared cluster (smallest id) if any.
*Moves.* The CEVS move set (add/split, remove, move, merge, new pair), so the
same network and features (Version A) apply; only moves after which every
cluster is still a 2-club are offered. Validity checks: add = the new vertex
reaches every member within 2 steps on owned edges (old distances only
shrink); remove/merge = full diameter check of the changed cluster.
*Start* = 2CCEDVS's final graph: one cluster per component with >= 2
vertices, owning that component's edges. Isolated copies (wasted splits) are
dropped, so the start cost is <= 2CCEDVS's k (equal when no copy is wasted).
*Core change.* The game asks the plug-in for moves, cost contribution and
the cleaned final cost (`moves`, `contribution`, `finish`); runners take a
`problem` argument (default "cevs"). The CEVS game is unchanged (tested).
*P3-M0 pass:* incremental cost = full recount after every move; every
offered move keeps all clusters valid and its cost change is exact; the
certificate is legal, uses only deletions/splits, has exactly k ops and ends
in disjoint 2-clubs; greedy never ends worse than the start
(`tests/test_twoclub_env.py`).
*Note for P3-M1.* 2-club is only hard on sparse graphs (dense ER graphs are
already 2-clubs, cost 0), so training/test graphs must be sparse: the
paper's LFR overlapping benchmark and Network Repository bio graphs, plus
sparse ER/BA/WS. The baseline is 2CCEDVS (D29-D34); the in-game greedy is
the unguided-search ablation.

**D58. P3-M1 setup: first 2-club training (decided 2026-10-21, before any run).**
*P3-M0 result.* The 2-club game tests passed on the PC without fixes
(`results/twoclub_env_speed.txt`). One greedy game already improves on
2CCEDVS by 30-45% (dense ER 30% n 40-100: 92 -> 58, 86 -> 58, 33 -> 18;
planted n = 100: 512 -> 356), but a step took 17-750 ms (all move lists
with their 2-club checks recomputed every step).
*Speed-up.* After a move only the move lists that may have changed are
recomputed (`TwoClubProblem.affected`): Z = vertices of every cluster changed
by the move (joined, left, merged, dissolved, or given an edge), then every
vertex in Z, next to Z, or in/next to a cluster that meets Z. Why this is
enough: a vertex's moves only look at its own clusters, its neighbours'
clusters, and pair counts and owned edges inside them, which change only
inside changed clusters. Checked by a test: after every step the cached lists
equal a full recompute. The CEVS game still recomputes everything (unchanged).
*Training* (`configs/rl_2club.json`, run twoclub_m1): Version A, same network
and DQN settings as M2, start = 2CCEDVS, sparse graphs with 20-40 nodes (ER
p 0.1-0.2, BA m 2-4, WS k 4-6, sparse planted, sparse LFR; the presets of
configs/generators.json), 40 fixed validation graphs (val_seed 58000),
wall-clock 6 h (the step speed after the speed-up is not known, so a step
budget could not be fixed), checks every 20 min, last 10 snapshots = team.
*Evaluation* (`experiments/eval_2club.py`): fresh graphs, seeds 300-304, the
five families at n = 20, 40 (training sizes) and 60, 100 (bigger), 100
graphs. Methods: 2CCEDVS, the game's start, equal steps (greedy vs learned
best.pt, one game of 2n steps), equal time 0.3 n s (greedy team of 10
different players vs the 10-snapshot team, CPU inference). Reference = best
answer of any method on that graph (no exact 2-club solver yet).
*Pass (P3-M1):* the learned player beats greedy at equal steps (more wins
than losses, Wilcoxon p < 0.05 over all graphs) and both beat 2CCEDVS. Equal
time is reported but not required, as for CEVS (D56: the claim is accuracy).
Runs unattended: `scripts/twoclub_m1.sh` (tests, speed, smoke, training,
evaluation, push).

**D59. P3-M1 result: 2-club** (`results/twoclub_m1_eval.csv`, `_summary.csv`,
`_curve.csv`; 100 graphs, 0 errors; run 2026-10-21/22). Mean % above the
best answer: 2CCEDVS 35.4, greedy one game 7.1, learned one game 5.4, greedy
team 0.3 n s 1.0, learned team 2.3. Equal steps learned vs greedy 39/47/14
(p = 0.011); n 20-40: 15/32/3 (p = 0.001), n 60-100: 24/15/11 (p = 0.29).
Learned vs 2CCEDVS 88/12/0 (greedy also 88/12/0). Equal time learned team
vs greedy team 26/53/21 (p = 0.40); the learned team's worse mean comes from
BA graphs (8.2 vs 1.3; losses 4/5 at n = 40 and n = 100). Games in 0.3 n s:
greedy 51.5, learned 38.5. Training curve: vs greedy -2 .. -0.4% while
exploring, best +0.98% at 263 min, -0.6% at the end (6 h), so the last-10
team includes weaker late snapshots; best.pt (single player) is the peak.
Reading: P3-M1 PASSES by the D58 rule (learned beats greedy at equal steps,
both beat 2CCEDVS): the same agent design improves decisions on a second
splitting problem. Weak spots, left for the Phase 4 final runs: BA graphs,
bigger graphs not significant, equal time a tie, one seed only.

**D60. Problem 3: split-only clustering (P3s-M0/M1 setup, decided 2026-10-26,
before any run).**
*Split rule (checked, as the plan required).* Firbas, Dobler, Holzer,
Schafellner, Sorge, Villedieu, Wissmann, "The Complexity of Cluster Vertex
Splitting and Company" (SOFSEM 2024; DAM 365, 2025; arXiv 2309.00504):
splitting v removes it, adds two copies, and makes every former neighbour
adjacent to AT LEAST ONE copy, i.e. INCLUSIVE splits (CEVS and 2-club use
exclusive splits). They show the covering view (cliques covering the edges)
is equivalent. Our problem: turn G into a cluster graph with the fewest
splits; k = number of splits = sum_v (#cliques containing v - 1) over an edge
clique cover. (The paper also studies "at most k split vertices"; we count
splits, the usual objective and the one in our headroom test.)
*Plug-in* (`src/rl/splitonly.py`): state = a feasible clique cover (every
cluster a clique of G, every edge covered), kept feasible by every move;
the CEVS move set restricted to feasible moves (add = split; remove only if
every pair it leaves stays covered; move; merge if the union is a clique;
'new pair' never applies). Same features and network (Version A), same
incremental move lists as 2-club (D58). Certificate: inclusive splits
("isplit", v, v1, v2, N1, N2 with N1 | N2 = N(v)), checked by an
inclusive replay that must end in a cluster graph with exactly k splits.
*Baselines.* No published heuristic exists (Firbas et al. give complexity
results only). Start and baseline: greedy clique cover (most new edges
first, redundant memberships pruned; `src/heuristics/clique_cover.py`, from
the planning code), best-of-N randomised greedy covers at equal time, and
the EXACT optimum by the clique ILP (src/cluster_vertex_splitting.exact) on
graphs with n <= 40 (120 s limit), so this problem gives true optimality gaps.
*Training/evaluation* (`configs/rl_splitonly.json`, run splitonly_m1): as
D58 but graphs with overlapping cliques (ER p 0.2-0.4, BA, WS k 4-8,
planted overlap 0.3, sparse LFR; 20-40 nodes), 6 h; test 100 fresh graphs
(n 20/40/60/100, seeds 300-304); equal steps (greedy vs learned best.pt),
equal time 0.3 n s (greedy team, learned team, best-of-N).
*Pass (P3s-M1):* learned beats greedy at equal steps (more wins than losses,
p < 0.05) and both beat the greedy cover; also reported: % above the
optimum and how often each player reaches it. Runs unattended:
`scripts/splitonly_m1.sh` (tests incl. 2-club/CEVS, speed, smoke, training,
evaluation, push; logs force-added since results/*.log is git-ignored).

**D61. P3s-M1 result (split-only) and the loss check (2026-10-27).**
*Result (results/splitonly_m1_*, 100 test graphs):* PASSES. % above the
reference: greedy cover 1.21, greedy 0.40, learned (one player, best.pt)
0.24 at equal steps; at equal time 0.3 n s greedy team 0.18, learned team
0.10, best-of-N 0.20. Learned vs greedy 21/74/5 (p = 0.0013), vs cover
59/41/0; equal time vs greedy 12/85/3 (p = 0.012), vs best-of-N 16/75/9
(p = 0.009). The gain is all on 60-100 nodes (17/30/3, p = 0.0009); on
20-40 nodes both reach the optimum on 40-42 of 50 graphs (4/44/2). Strong
on ER/planted, ties on BA/WS/LFR. Little room overall: the start is only
1.2% above the reference and 3 of 4 games tie.
*Loss of ~1e7 is a logging artefact, not divergence.* Every logged value is
an exact integer multiple of 1e9 / 64 / 500 (batch 64, mean of 500 steps):
a state where no vertex has a move (common in split-only: covers are often
already locally optimal) stores an action whose Q is MASKED = -1e9. Its
Huber term is ~1e9 / 64 but masked_fill gives it zero gradient, so training
was unaffected (CEVS/2-club never hit such states; their loss is ~1e-3).
Fix: `Agent.learn` now reports the loss over actions with a move only;
gradients unchanged, so no retraining.
*Flat validation curve = no room, not no learning:* on the 40 validation
graphs (20-40 nodes) random play is only 0.57% worse than greedy and 30-35
games tie, so the curve cannot move; the effect shows on larger graphs.
Kept as is; refine in Phase 4 (e.g. train on 40-60 nodes).

**D62. Paper scope: overlapping clustering only; planarization dropped
(2026-10-27).**
*Feasibility check (Phase 3 rule: code, baselines, test graphs).*
Baselines: no published heuristic with code or checkable results for the
planar splitting number of general graphs (Eades & Mendonca 1993 heuristic
not available; 2023-2025 work is complexity/FPT theory or splits drawings
to cut crossings, a different objective). Fit: the state would be an
assignment of each vertex's edges to its copies, not a cluster family, so
it needs a new state, moves and features rather than a plug-in. Speed: every
candidate move needs a planarity test (O(n), Python), i.e. seconds per step
at n = 100. Positives: Euler lower bound splits >= ceil((m+6)/3) - n, known
optima for K_n and some K_{m,n}, Rome/North test graphs.
*Decision (user, option 1 of 3):* the paper claims RL for vertex splitting
in OVERLAPPING CLUSTERING (CEVS, 2-club with splitting, split-only), not
for vertex splitting in general. Planarization is named as future work (no
computational study of planar splitting heuristics exists yet). A time-boxed
pilot (K_n, K_{m,n}, ~2 weeks) stays possible after the Phase 4 runs.
*Updated:* CLAUDE.md goal/plan/status; paper title, aim, contributions
(incl. split-only finding, D61), comparison table and gap
(docs/paper/main.tex); chapter build (docs/build/chapter.js,
litmap_chapter.py); slides (docs/presentation/claude_design_package/
SLIDES.md). Left as the historical record: the submitted proposal
(docs/build/build.js, figs.py, litmap.py, litmap_wide.py).

## Phase 4: final evaluation

**D63. Dense lower bound, take 3: exact pricing only when the heuristic
fails (2026-10-27).** The D37 check (results/archive/dense_check.csv,
planted n = 40) still gave a proven bound of 0, although the LP value
already equalled the best known k (86/86, 88/88, 79/79). Cause: the exact
pricing MILP ran in EVERY iteration (up to 120 s each in dense_headroom), so
900 s allowed only 13-16 iterations; before convergence the bound needs a
tiny pricing gap delta (Farley: (LP)/(1 + delta) - n - |E| > 0 needs
delta < ~0.2 here, because the k scale subtracts n + |E| = 426 from an LP of
512), and the MILP's delta on dense graphs stays far above that.
*Fix* (`cevs_lower_bound`): standard column generation. Heuristic pricing at
the true duals alone while it finds columns (cheap iterations; at most
`heuristic_share` = 70% of the time), the exact MILP only when it finds none
(or after that), with the remaining time as its limit (pricing_time = None).
At convergence the MILP only has to prove "no improving cluster", and then
the bound equals the LP value. Bound formulas, smoothing and validity
unchanged.
*Measurement* (`experiments/dense_bound.py`): proven bound on all 151 M3
graphs (60-100 nodes + PACE 41-100); starting columns from 30 s of local
search; UB = best of that and M3's best known. Summary = % above the PROVEN
bound per method (an upper limit on the distance to the optimum) and how
often the best known answer is proven optimal. The bound is per graph, so
the final Phase 4 evaluation on the same graphs reuses the CSV.
*Gate* (`scripts/phase4_bound.sh`): the 3 graphs above, 900 s each; pass if
the bound is >= 95% of the best known on 2 of 3; only then the ~10 h run.
If it fails: next step is a faster exact pricing (combinatorial
branch-and-bound instead of the MILP), not more time.
*First PC run crashed (fixed):* the progress report ran before the first
exact pricing call, with best_lag = -inf, so ceil(-inf) raised
OverflowError on every graph (tests pass no progress callback). It now
reports 0 until a bound exists. Also: dense_headroom/dense_bound rerun
graphs whose row has an error (before, they counted as done), and
phase4_bound.sh commits with a fallback git identity (WSL git had none).
*Result (PC, 2026-10-27; results/phase4_bound_gate.log): GATE FAILED.*
After 900 s the proven bound was 0 / 18 / 0 against best known 86 / 88 /
79; the LP value already equalled the best known (86.0 / 87.6 / 79.0), but
column generation never converged, so nothing is proven. The ~10 h run did
not start (as designed).

**D64. Dense bound dropped; claim = better than the heuristics where exact
solving fails; scale test on 200-1,000 nodes (2026-10-27).**
*Decision:* no further work on a proven dense bound (a faster exact pricing
would be a solver project, not the paper's contribution). The paper reports
(1) the distance to the OPTIMUM where the exact solver proves it (sparse CEVS
graphs, split-only n <= 40, the ILP rows of the scale test) and (2) on dense
graphs the distance to the best answer any method found, stating that no
optimality proof exists there. The near-equal LP values of D63 are mentioned
only as an unproven indication. The central claim is comparative: at the same
time budget, the learned teams beat greedy, local search, best-of-N and
GHCEVS on graphs the exact solver cannot solve.
*Why a scale test:* M3 stopped at 100 nodes; D26 showed the ILP solves SPARSE
graphs up to 2,000 nodes, so "big" alone is not hard; big AND dense is.
*Setup* (`experiments/eval_scale.py`, `configs/rl_scale.json`,
`scripts/phase4_scale.sh`): ER 30%, planted overlapping clusters (sizes
10-40, 25% overlap, 10% deleted, 5% random added edges) and dense LFR (k 30,
maxk 60, mu 0.3, communities 30-80, 20% overlap); n = 200, 500, 1,000; seeds
400-404 (45 graphs, never used before). Agents: the frozen method (D56),
pace_wide_s0-2 as three 10-snapshot teams on the CPU with 1 thread (no new
training; trained on 20-40 nodes). Methods per graph, all from GHCEVS, same
wall-clock budget b: greedy team (D44), the 3 learned teams, iterated local
search, best-of-N GHCEVS (which always finishes one run, so it may exceed b on
the biggest graphs; its time is recorded). Then the cover ILP (300 s,
at most 200,000 candidate clusters): optimum, best found, or why it failed.
No equal-steps column here (equal time is the headline at scale).
*Budget rule:* b = 0.3 n s; if the slowest player could not finish 2 full
games (2n steps each) in b, b is raised to that time, capped at 900 s. Step
times come from a probe on the first seed of each (family, n). A group is
dropped (and listed) if GHCEVS takes > 900 s, the probe fails or times out
(40 min), or one game needs more than 900 s.
*Report:* % above the best known per group and per size (does the learned
advantage grow with n?), learned (mean over the 3 seeds) vs each baseline
(wins/ties/losses, Wilcoxon), each seed vs greedy, % above the optimum on the
ILP-solved graphs, ILP outcome per size, games played.
*Pass rule (stated before the run):* learned beats greedy and local search
over all graphs at p < 0.05, and on the 1,000-node groups it is not worse than
greedy. Workers: 4 (WORKERS=2 if RAM < 32 GB); all methods of one graph run in
the same worker, so every method sees the same CPU load.

**D65. Leave-one-type-out generalisation (2026-10-27).** Question: does the
agent learn something general about splitting, or only the graph types it
trained on? Design B of two options (A = train on one type, test on all):
for each of the six types of the wide mix (ER, planted, BA, WS, dense LFR,
PACE) one model trained on the other five, removed from training AND
validation (otherwise best.pt would be chosen on the held-out type);
`configs/rl_loo_<type>.json`, everything else identical to
`rl_pace_wide.json` (1.2 M game steps; `tests/test_loo.py`). The wide models
pace_wide_s0-2 (all six types) are the reference, so no retraining of them.
Seeds 0-2 -> 18 new training runs (about 2.4 h each, 2 in parallel).
*Evaluation* (`experiments/eval_loo.py`, `configs/rl_loo_eval.json`): full
grid, every model on every graph: per synthetic type 5 new seeds (500-504)
at 40 (training size) and 100 nodes (ER p 0.4, planted as M3, BA m 6, WS k 10
p 0.2, dense LFR as M3; all inside the training ranges) plus the 31 PACE test
graphs. Equal steps (best.pt, one game) and equal time 0.3 n s (10-snapshot
teams, greedy team D44, local search), CPU 1 thread, one graph per worker.
*Primary endpoint (stated before the run):* on each type, the model that
never saw it (loo_<type>, team, equal time, mean over seeds) vs the greedy
team. Secondary: vs wide (what not seeing the type costs) and the grid.
Reading: loo beats greedy on a type = generalises to that unseen type;
loo = wide = the type adds nothing to training.
*Run* (`scripts/loo.sh`): smoke -> stage1 (seed 0, ~7 h training + ~1 h
evaluation, EXPLORATORY) -> stage2 (seeds 1-2, ~15 h + ~3 h, main result).
Starts only after the D64 scale test (wall-clock budgets must not share the
machine with training); the script refuses while eval_scale runs.
*Fix during the run (2026-10-28):* the ILP's 300 s limit only applied to the
MILP, not to listing the candidate clusters, so on the 500-node ER graphs the
listing ran for hours (about 9-10 h per graph) until the 20 M search-node cap.
`candidate_clusters` now takes a deadline (checked every 10,000 search nodes)
and `solve_cover` passes t0 + time_limit and gives the MILP only the rest.
The heuristic and learned columns are unaffected; the ILP column reads
"time limit reached ..." instead of "more than 20000000 search nodes".
Earlier experiments are unchanged (their rows are final; the stricter limit
only matters where listing alone took longer than the limit).
*Early look (7 graphs, 500 and 1,000 nodes, reported by the PC):* the learned
teams beat GHCEVS and best-of-N but are BEHIND the greedy team and local
search (e.g. 500-node ER: learned 35,624-36,057, greedy ~35,300, local
search ~34,900, GHCEVS/best-of-N ~37,100-37,500). Not a result yet (partial,
no summary); see the D64 pass rule.
*First run stopped (2026-10-28; results/scale_eval.csv, 9 graphs).* The
budget rule failed: under real load steps were ~2.5x slower than the 50-step
probe (er30 n=500: probe 0.30 s/step, real ~0.8 s), so NO method finished one
game (e.g. 1,300-1,500 of 2,000 steps at n=1,000) and only one snapshot per
team played. Probe: er30 n=1,000 timed out, planted n=1,000 dropped. Still
informative, % above best: local search 0.00 on all 9; greedy team 0.85-1.55;
learned teams 1.9-7.8; best-of-N 6-23; GHCEVS 7-30; ILP failed on all 9. On
er30 n=500 learned seed 0 made MORE steps than greedy (809-855 vs 731-752)
and was still 2-3% worse: on 500+ nodes the learned choices themselves look
worse (trained on 20-40), not only slower. Each step rescans every vertex's
moves; local search does not, which is why it scales better at equal time.

**D66. Scale test, take 2 (2026-10-28).** `experiments/eval_scale2.py`,
`configs/rl_scale2.json`, `scripts/phase4_scale2.sh`. Same agents, generators
and graph seeds as D64; best-of-N left out (far behind).
*Part A* (200 nodes seeds 400-404, 300 nodes seeds 400-402; er30, planted,
dense LFR; 24 graphs): equal steps = one FULL game (2n steps) each for greedy
and each seed's best.pt, timed; equal time with b = max(0.3 n, 3 x the
slowest of those full games), capped at 1,500 s, measured in the same job
under the same load, so every team plays about 3 games or more (games
recorded); then the ILP (300 s, now including the listing).
*Part B* (500 nodes, seeds 400-402, er30 and dense LFR; 6 graphs): one full
game each, no clock; local search gets the time of greedy's game.
Question B answers: are the learned CHOICES worse on 500 nodes (then the fix
is training on bigger graphs), or was D64 only truncation?
*Pass rule A (stated before the run):* learned (mean of 3 seeds) beats greedy
at equal time over part A at p < 0.05. Reported regardless: where (n) local
search overtakes the learned teams.
*Speed fix, identical results:* the per-vertex 'cost share' feature scanned
all n vertices (O(n^2) per step). `GameClusterState` (src/rl/env.py) keeps a
running wrong-pair count per vertex; local search keeps the plain
ClusterState. tests/test_env.py checks costs, counts and the feature against
the plain state and the O(n) formula along random and greedy games. The
move lists are still recomputed for every vertex each step (on dense graphs
almost every vertex is affected by a move, so the D58 trick would gain little).
*Result (2026-10-31; results/scale2_eval.csv, scale2_summary.csv).* Pass rule A
FAILED: over all of part A at equal time, learned (mean of 3 seeds) vs the
greedy team 8 wins / 1 tie / 15 losses (n=200 5/0/10, p = 0.80; n=300 3/1/5,
p = 0.74). By type (post hoc, not the pre-stated rule), % above best at equal
time: ER 30% learned wins every graph (n=200 0.50 vs greedy 3.19, local search
2.35; n=300 0.48 vs 1.92 / 1.32; 8/0/0, sign test p = 0.008) and beats local
search; dense LFR loses every graph (1.63 / 2.51 vs greedy 0.72 / 0.73, local
search 0.00); planted ~0 for all (no room). Teams played 2.4-2.6 games vs
greedy 3.2 in b. Part B (500 nodes, one full game, no clock): learned loses
all 6 (2.29% vs greedy 0.61%, local search 0.00), so the learned CHOICES are
worse at 500 nodes, not only slower (answers the D66 question: training on
bigger graphs would be the fix; not done, future work). ILP proved 0/24.
Paper reading: the advantage holds on dense random graphs up to 300 nodes
(7-15x the training sizes); on structured dense graphs and at 500+ nodes
local search is better. Reported as the scale limit, with the failed rule.

**D67. Final experiment list frozen (decided 2026-10-31).** Nothing is added
unless a reviewer asks for it; everything else is future work (2-club BA
check, training on bigger graphs, dense bounds, Version B, planarization).
Runs (`scripts/final_runs.sh`):
1. PACE reserve exact051-056, `experiments/eval_speed.py --part reserve`
   (frozen method D56: wide agents, CPU inference; GPU agents as the speed
   comparison). D56 kept it sealed because the speed gate failed; it is opened
   now anyway as the one honest, never-seen real-graph result, and reported
   whatever it shows (no protocol change after it).
2. 2-club and split-only, training seeds 1 and 2, same configs as seed 0,
   names twoclub_m1_s<seed>, splitonly_m1_s<seed>; each evaluated on the same
   100 test graphs (eval_2club / eval_splitonly --name). Paper reports the
   mean over seeds 0-2 next to seed 0.
3. Leave-one-type-out (D65): DROPPED (2026-10-31; the full list was ~2.5 days
   and the user stopped it). Future work / only if a reviewer asks.
*Budget change for item 2 (2026-10-31, before any seed-1/2 result):* seed 0
trained alone for 360 wall-clock minutes. To fit one night, the 4 new runs
train side by side, each with a fixed game-step budget = the steps seed 0
reached (read from its training log; split-only 3,301,120; 2-club about
3.0 M), checks every 1/18 of the budget (about every 20 min as for seed 0),
exploration over the same fraction. Same data and budget in steps, so seeds
are comparable; the evaluations still run one at a time (wall-clock budgets).
The first wall-clock attempt of twoclub_m1_s1 (killed after about 1 h) is
deleted, not resumed.
*Result 1, PACE reserve (2026-10-31; results/speed_reserve*.csv, 6 graphs):*
% above best, wide agents on the CPU vs greedy team / local search:
equal steps 2.97 vs greedy 2.92 (1/0/5); 0.1 n s 2.63 vs 2.37 / ils 2.77
(2/1/3); 0.3 n s 0.72 vs 1.21 / ils 2.58 (3/2/1, p = 0.38; vs ils 5/1/0,
p = 0.06). Teams played 2.3-2.8 games vs greedy 3.7 at 0.3 n. Reading: on
never-seen real graphs the learned team is level with greedy (better mean at
0.3 n, not significant on 6 graphs) and ahead of local search; reported as is.
Then: write the paper (results section first, from the CSVs as they stand).
