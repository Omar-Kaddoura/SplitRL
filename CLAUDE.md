# RL for Vertex Splitting (Cluster Editing with Vertex Splitting)

## Goal
Show that a reinforcement-learning policy improves vertex-splitting heuristics.
Target: a Q1 journal paper. Keep explanations to me short and simple.

## Problem: CEVS (Cluster Editing with Vertex Splitting)
- Input: simple, unweighted, undirected graph G.
- Goal: turn G into a cluster graph (disjoint union of cliques) using the
  fewest operations.
- Operations: add edge, delete edge, split vertex.
- Split (as defined in the baseline paper): for a conflict triple (u, v, w)
  (edges uv, vw present, uw missing), replace v by v1, v2 with
  N[v1] ∩ N[v2] = ∅, u ∈ N(v1), w ∈ N(v2).
- Main metric: total number of operations k. Also report #splits, runtime,
  and clustering quality (FBCubed, within-cluster average distance) when
  ground truth exists.

## Main baseline: Greedy CEVS heuristic (GHCEVS)
Paper: `papers/A_Greedy_Heuristic_for_Cluster_Editing_with_Vertex_Splitting.pdf`
(Abu-Khzam, Barr, Fakhereldine, Shaw — AI4I 2021, pp. 38–41).
Text extraction of this PDF is garbled; render pages to images to read it.

Summary of the method:
1. Edge polishing with thresholds P_Th = 0.75, F_Th = 0.25: an edge/pair uv
   is "permanent" if its common-neighbor ratio (see paper's formulas) is ≥ P_Th,
   "forbidden" if ≤ F_Th.
2. Repeat until no conflict triple remains:
   - If splitting is allowed and (u, v, w) is a *splitting conflict triple*
     (uv and vw permanent, uw forbidden): split v. Let u be the neighbor of v
     with the most common neighbors; N(v1) = N[u] ∩ N(v), N(v2) = N(v) \ N(v1).
   - Otherwise do the lowest-cost edge edit (add uw, or delete uv / vw).
   - After each operation, re-check polishing on affected edges.
3. Costs: adding uv = ops needed to connect neighbors of u and v;
   deleting uv = min ops to disconnect common neighbors of u and v from the
   rest of N[u] or N[v].

Known gaps / ambiguities (decide, then record in DECISIONS.md):
- Order in which conflict triples are picked is not specified.
- Edit-cost definitions are informal.
- Pseudocode lines 7–9 appear to delete both uv and vw in one branch
  (likely a typo; probably "delete uv, else delete vw").
- The synthetic graph generator is not described; no code is published.

## Secondary baseline
Abu-Khzam, Isenmann, Thoumi (2024), "Correlation Clustering with Overlap:
a Heuristic Graph Editing Approach", arXiv 2412.02704. Different target
(2-clubs + edge deletion + splitting), evaluated on LFR overlapping
benchmark and Network Repository bio graphs. Use for datasets and as a
secondary comparison.

## RL template: Li et al. (IEEE TNNLS 2025, Q1)
Paper: `papers/Deep_Graph_Reinforcement_Learning_for_Solving_Multicut_Problem.pdf`
("Deep Graph Reinforcement Learning for Solving Multicut Problem",
vol. 36, no. 7, pp. 12707–12720). Open-source code to adapt:
https://github.com/lizhenchen/DGRL_solve_multicut

Their design (multicut / correlation clustering, no overlaps):
- MDP ("EC-MDP"): state = current contracted graph + original graph with
  cut marks; action = contract (merge) one edge; reward = improvement in
  objective; terminate when no positive-weight edge remains; gamma = 0.95.
- Network (SS2V): structure2vec-style GNN on BOTH graphs ("bilevel"),
  K = K' = 2 message-passing rounds, 64-dim embeddings; ablation showed
  both graphs are needed and 2 rounds is best.
- RL: 3-step dueling double DQN (D3QN), replay memory, AdamW, cyclical LR,
  epsilon 0.3 -> 0.05, graph batch 10.
- Test time: ensemble of H = 10 saved policies, keep best solution
  (big gain from H = 1 to ~3).
- Data: 500 train / 50 val / 50 test graphs; 20, 40, 60 nodes; BA, WS, ER;
  real sets cropped to 25–50 nodes. Generalization tested on 80–120 nodes.
- Baselines: ~10 solvers (greedy GAEC, node aggregation, local search KLj,
  fusion moves, CGC) + exact CPLEX as gold standard.
- Results: H = 10 beat all non-exact solvers; H = 1 beat greedy methods but
  not always local search. Greedy was only ~2–4% worse than optimal, and
  that was enough for Q1. Our split-only headroom test showed 6–10%.
- Their future work lists reversible actions and extending to more graph
  partitioning problems — our paper extends to overlaps via splitting.

Key differences for us (risks to handle):
- Our graph GROWS with splits (theirs shrinks) -> cap episode length,
  track original vertex of every copy.
- Several action types (add / delete / split + neighbor division) ->
  factor the action: pick conflict triple, then pick operation; use
  action masking for invalid moves.
- Unweighted CEVS: every op costs 1 -> reward ties; consider shaping, e.g.
  reward = -1 per op plus change in #conflict triples (report both).
- Always compare H = 1 and H = 10 against best-of-N baselines fairly
  (same N / same time budget).

## Existing code
`src/cluster_vertex_splitting.py` — from the planning phase. Solves the
SPLIT-ONLY variant (no edge edits): exact ILP, greedy, best-of-N, planted
generator. Headroom finding on that variant: greedy is ~6–10% worse than
optimal on dense/larger random graphs (n = 18–26), best-of-50 still ~4–5%
worse; near-optimal on planted overlapping clusters. Reuse its structure,
but CEVS needs its own exact solver.

## Plan (do in order; confirm each step works before the next)
1. Reimplement GHCEVS faithfully. Unit-test on tiny graphs with known answers.
   Write every interpretation choice to DECISIONS.md.
2. Graph generators: planted overlapping clusters + noise (known upper bound
   on k), Erdős–Rényi, LFR overlapping benchmark.
3. Exact CEVS solver for small graphs (ILP or branch-and-bound) to get
   optimal k.
4. Stronger non-learned baselines: best-of-N randomized GHCEVS, local search.
5. Headroom test for CEVS: GHCEVS and best-of-N vs optimal. If the gap is
   small everywhere, stop and report before building RL.
6. RL environment, modeled on Li et al.'s EC-MDP: state = current graph +
   original graph with split/edit marks; factored action = conflict triple,
   then operation (add / delete / split, plus neighbor division); reward =
   -1 per operation (optionally shaped); ends when graph is a cluster graph.
7. Agent: adapt Li et al.'s code (bilevel GNN + N-step D3QN). Start on tiny
   graphs (10–20 nodes), then 20 / 40 / 60 nodes. Use ensemble inference
   (H = 1 and H = 10).
8. Evaluation (mirror Li et al.): 500/50/50 splits; BA, WS, ER + planted
   overlapping clusters + LFR; baselines = GHCEVS, best-of-N, local search,
   exact solver on small graphs; generalization to larger graphs and other
   graph types; ablations (each learned decision, bilevel vs single graph,
   H); runtime.

## Rules
- Fixed seeds; configs in files; results saved as CSV in `results/`.
- Never report a result without the baseline run on the same graphs.
- Keep code simple and modular: `src/heuristics/`, `src/exact/`,
  `src/generators/`, `src/rl/`, `experiments/`.
