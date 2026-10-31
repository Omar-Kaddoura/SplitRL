# RL for Vertex Splitting

## Goal
Show that reinforcement learning (RL) improves vertex-splitting decisions
in OVERLAPPING CLUSTERING (scope fixed by D62, 2026-10-27): one agent, three
clustering problems with splitting (CEVS, 2-club with splitting, split-only
clustering). Planarization by splitting is OUT of this paper (future work):
never claim "vertex splitting in general". Paper title: "Learning Where to
Split: Reinforcement-Learning-Guided Local Search for Overlapping Clustering
by Vertex Splitting". Target: a Q1 journal paper whose
contribution is the RL method only; exact solvers, lower bounds and plain
local search appear as evaluation tools and as the ablation, not as
contributions. Keep explanations to me short and simple; I am a visual
learner (pages with diagrams help).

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
     (uv and vw permanent, uw forbidden): split v. Let u be the endpoint,
     between u and w of the triple, the one with more common neighbours
     with v (DECISIONS D10); N(v1) = N[u] ∩ N(v), N(v2) = N(v) \ N(v1).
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

## Second published competitor (2-club problem)
Abu-Khzam, Isenmann, Thoumi (2024), "Correlation Clustering with Overlap:
a Heuristic Graph Editing Approach", arXiv 2412.02704. Target: disjoint
2-clubs via edge deletion + splitting; heuristic 2CCEDVS, evaluated on LFR
overlapping benchmark and Network Repository bio graphs (F-score, intra/inter
cluster distance). Reimplemented from the paper in `src/heuristics/twoclub.py`
(choices D29-D34; authors not contacted). Also used as baselines there:
ClusterONE, MCL, KaPoCE (PACE 2021 heuristic winner, cluster editing without
splitting, public code).

## RL template: Li et al. (IEEE TNNLS 2025, Q1)
Paper: `papers/Deep_Graph_Reinforcement_Learning_for_Solving_Multicut_Problem.pdf`
("Deep Graph Reinforcement Learning for Solving Multicut Problem",
vol. 36, no. 7, pp. 12707–12720). Code (reference only; we write our own
agent, decided 2026-10-04): https://github.com/lizhenchen/DGRL_solve_multicut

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
- Our graph GROWS with splits (theirs shrinks); in the improvement design
  this is handled by working on cluster families (copies = memberships).
- Several move types -> Version A lets the agent pick only the vertex;
  Version B adds the move choice, with masking of invalid moves.
- Unweighted CEVS: every op costs 1 -> many ties; reward = improvement over
  the best score so far (ECO-DQN style).
- Always compare H = 1 and H = 10 against best-of-N baselines fairly
  (same N / same time budget).

## Status (2026-10-04)
Done and tested (details and every interpretation choice in DECISIONS.md):
- `src/heuristics/ghcevs.py` GHCEVS; `best_of_n.py`; `local_search.py`
  (our iterated local search over cluster families; becomes the search the
  RL agent guides); `twoclub.py` 2CCEDVS.
- `src/exact/cover_ilp.py` exact CEVS (cluster-cover ILP; optimal on sparse
  graphs up to 2,000 nodes, fails on dense graphs from about 60 nodes / 30%
  density); `brute_force.py`; `lower_bounds.py` (column-generation bound:
  tight on sparse graphs, NOT working on dense graphs yet, D35-D37).
- `src/generators/` planted, ER/BA/WS, LFR (patched build), PACE 2021 loader.
- Headroom results (results/*.csv): GHCEVS is 12-330% above optimal/best;
  local search is within ~0.4% on structured and real dense graphs, but
  1-3% off after 60 s and 4-6% off after 1 s on dense random graphs. RL's
  target: better/faster choices of where to act, on dense graphs.
- Proposal: docs/proposal/Research_Proposal.docx (local only; build scripts in docs/build),
  literature map with 4 themes / 40 papers.
- Phase 2: M0 passed (game correct; 3-10 ms per step at 40 nodes). M1 passed
  (tiny graphs, 30 min on the RTX A4500): learned 0.65% gap / 90% optimal /
  14.8 steps to optimum vs greedy 1.18% / 86.7% / 18.3 vs random 29% / 12% /
  35.7. M2 run (3 h training, 115 test graphs; D43): one learned player =
  greedy (p = 0.68); best of 10 snapshots beats best of 10 greedy seeds
  (1.33% vs 1.76% above best, p = 0.0003); at 5 s ties greedy, beats our
  local search; 3x fewer steps per second. Go/no-go not cleanly passed.
  Next (2026-10-06): Step 1 fairness check (eval_fair.py, D44: learned
  ensemble vs 10 DIFFERENT greedy players) -> Step 2 Version B (agent picks
  vertex and move) -> Step 3 speed (fewer network calls, faster moves).
  Step 1 done (D45): learned 10-snapshot team beats 10 DIFFERENT greedy
  players (0.32% vs 0.64%, p = 0.0009) -> the team gain is learning, not
  variety; one learned player still = greedy. Strongest on ER 50% / LFR.
  Step 2 code ready (D46): Version B, agent picks vertex + move type
  (configs/rl_m2b.json, compare_runs.py m2 m2b). Run (D47): single B
  player = greedy overall (p = 0.95) but beats it on ER 50% (20/6,
  p = 0.003); loses on PACE/LFR and at equal time (3.5x slower); training
  curve still rising at 3 h.
  Overnight run (D48/D49): on bigger ER graphs (60-100 nodes, unseen
  sizes) single learned players beat greedy (A 38/9, p = 3e-5; B 32/18) and
  teams win clearly (B 43/7, p = 7e-7); network overhead only 1.1-1.3x
  there. B trained 8 h: single player beats greedy on 20-40 nodes too
  (p = 0.04); equal time on small graphs still loses. Equal time on big
  graphs not yet tested.
  M3 code ready (D50, eval_m3.py): 151 bigger/unseen graphs (ER, LFR,
  planted 60-100; PACE 41-100), equal steps + equal time (0.1n, 0.3n s)
  vs greedy team, local search, best-of-N. Result (D51): Version A PASSES
  at equal time (0.3n s: A 0.44% above best vs greedy 1.68%, local search
  3.86%, GHCEVS 96%; A beats greedy 90/35, local search 113/16); on ER
  graphs 77/12 vs greedy. Weak: real PACE graphs (greedy better) and
  Version B (does not generalise to 60-100 nodes).
  PACE follow-up code ready (D52, branch codex/pace-wider-training): Version A
  retrained with the M2 mix vs a wider mix (+ BA, WS, LFR, 12 PACE training
  graphs), equal 1.2 M game steps, seeds 0-2; PACE split train 002-013 / val
  014-016 / test 017-047 (= M3's PACE group); scripts/pace_mix.sh.
  Result (D53): wide helps but does NOT fix PACE by the D52 rule (PACE equal
  time: wide 0.93% vs orig 1.21%, p = 0.14, seed 1 reversed; greedy team
  0.70%). Wide is better on synthetic (1.11 vs 1.58, beats greedy 2.41) and
  as single player; kept as default mix. Main gap = speed: greedy team plays
  11.8 games vs 6.3 per PACE graph. Next: Step 3 speed (D54): profile first
  (experiments/step_profile.py), option reuse = k (one network call per k
  steps); then quality check, then the sealed PACE reserve exact051-056.
  Profile (D55): GPU network call = fixed ~4 ms/step, CPU 1 thread 0.6-1.5 ms
  with identical choices; PACE steps are cheap (~4 ms), hence the 2x gap.
  reuse dropped. Test code ready (experiments/eval_speed.py): speed gate on
  PACE train/val -> PRIMARY sealed reserve exact051-056 -> secondary 31 test
  graphs, wide agents on CPU vs GPU vs greedy team. Speed gate FAILED
  (CPU teams 0.65 of greedy's steps, gate 0.8), reserve still sealed.
  D56: CEVS closed for now, claim = accuracy, not speed; method frozen
  (Version A, wide mix, CPU inference); Phase 4 to-do: distance to optimum
  on dense graphs, honest PACE reporting, final clean run.
- Phase 3 started (D57): 2-club plug-in src/rl/twoclub.py (clusters + edge
  owners, start = 2CCEDVS, same moves/network); game core now takes a
  problem plug-in. P3-M0 passed (tests ok on the PC; one greedy game
  improves 2CCEDVS by 30-45%; steps were slow, 17-750 ms).
  D58: incremental move lists for 2-club; first training twoclub_m1
  (sparse 20-40 nodes, 6 h) + evaluation vs greedy and 2CCEDVS on 100
  graphs (n 20-100); scripts/twoclub_m1.sh runs it all unattended.
  Result (D59): P3-M1 PASSES: learned beats greedy at equal steps (39/14,
  p = 0.01; 2CCEDVS 35% above best -> learned 5.4%, greedy 7.1%); equal
  time a tie (26/21); weak on BA graphs; refine in Phase 4.
- Problem 3 split-only (D60): Firbas et al. use INCLUSIVE splits; k = #splits
  over an edge clique cover. Plug-in src/rl/splitonly.py, baselines greedy
  clique cover + best-of-N + exact ILP (n <= 40); scripts/splitonly_m1.sh
  (tests, 6 h training, evaluation on 100 graphs).
  Result (D61): P3s-M1 PASSES: learned beats greedy at equal steps (21/5,
  p = 0.001; cover 1.21% above best -> greedy 0.40%, learned 0.24%) and at
  equal time (12/3, p = 0.012); gain only on 60-100 nodes, little room
  overall. Loss ~1e7 was a logging artefact (masked actions, no gradient);
  fixed in Agent.learn, no retraining.
- D62: scope = overlapping clustering only; planarization dropped (no
  published heuristic or code, needs a new state, planarity test per move).
  Paper (docs/paper/main.tex), chapter and slides updated; the submitted
  proposal (docs/build/build.js) is left as the historical record.
- Phase 4 started. D63: dense bound fixed (exact pricing only when the
  heuristic finds nothing; the old loop never converged); experiments/
  dense_bound.py measures % above the PROVEN bound on all 151 M3 graphs;
  scripts/phase4_bound.sh (tests -> 20-min gate on 3 dense graphs -> ~10 h
  run). Gate FAILED (bound 0/18/0 vs best 86/88/79 after 15 min).
- D64: dense bound dropped. Claim = learned beats the heuristics at equal
  time where exact solving fails; distance to the optimum only where the ILP
  proves it. Scale test: experiments/eval_scale.py, scripts/phase4_scale.sh
  (ER 30%, planted, dense LFR; 200/500/1,000 nodes; 3 training seeds; ILP
  last). STOPPED: budget rule broke (no full games on 500-1,000 nodes); on
  those 9 graphs local search best, greedy ~1%, learned 2-8% above.
- D66: scale test take 2: part A 200/300 nodes with budgets from full games
  (>= 3 games), part B 500 nodes equal steps only; scripts/phase4_scale2.sh.
  O(1) cost-share feature (same results). Result: pass rule FAILED overall
  (equal time 8/1/15 vs greedy); by type ER 30% learned wins 8/8 (0.5% vs
  greedy 1.9-3.2%, beats local search), dense LFR loses all, planted no room;
  500 nodes learned loses 6/6 (choices worse, not only slower).
- D67: final list FROZEN: PACE reserve -> 2-club + split-only seeds 1-2
  (4 trainings side by side, step budget = seed 0's; ~12 h overnight,
  scripts/final_runs.sh), then write. D65 leave-one-type-out DROPPED.
  Nothing new unless a reviewer asks. PACE reserve done: equal time 0.3 n
  learned 0.72% vs greedy 1.21% vs local search 2.58% (3/2/1, n.s., 6 graphs).
- D65: leave-one-type-out (6 models, each the wide mix minus ER / planted /
  BA / WS / LFR / PACE; 3 seeds) vs the wide models and greedy on every type;
  scripts/loo.sh smoke|stage1|stage2. Dropped by D67 (future work).
Next: run scripts/final_runs.sh on the PC; meanwhile write the results
section from the existing CSVs.
Open: Google Scholar novelty check; proposal main text still has the old
framing; bio networks not loaded.

## Plan (do in order; confirm each checkpoint before the next)
Phase 2 - RL-guided local search for CEVS (decided 2026-10-04):
- Design: improvement MDP in the style of ECO-DQN (Barrett et al. 2020).
  State = graph + current cluster family (+ per-vertex features: move gains,
  #clusters, #conflicts, steps since last moved; global: current vs best
  score, steps left). Actions = move one vertex (split / move / remove /
  merge), reversible. Reward = improvement over the best score so far.
  Fixed episode length (~2n steps). Start from GHCEVS's clusters.
- Problem-independent core: the game knows vertices, clusters and moves;
  each problem is a plug-in (move costs, allowed moves, target). CEVS first.
- Version A first: the agent picks WHICH VERTEX; a rule picks the best move
  for it. Version B (agent also picks the move) only if A works.
- Network: own implementation (not Li et al.'s code), GNN with 2
  message-passing rounds, 64-dim embeddings, two edge types (original edges +
  same-cluster links, the bilevel idea of Li et al.). PyTorch + PyTorch
  Geometric on the PC's GPU.
- Learning: n-step dueling double DQN, replay memory, target network,
  epsilon 0.3 -> 0.05; train on fresh dense graphs with 20-40 nodes; fixed,
  saved validation/test sets.
- Checkpoints: M0 environment correct (incremental costs = full recount,
  legal replay); M1 tiny graphs (10-15 nodes, optimum known): learns to reach
  the optimum in fewer steps than random; M2 (go/no-go) dense 20-40 nodes:
  learned vs unguided search at equal steps AND equal time - if RL is not
  better, stop and rethink; M3 generalisation (60-100 nodes, PACE, unseen
  graph types).
- Comparison: same budget for all; unguided search (ablation), random
  choices, GHCEVS, best-of-N; H = 1 and H = 10; several seeds.
- Training time per run: quick checks <= 30 min, main experiments 2-4 h,
  final runs overnight (<= 12 h); save checkpoints so runs can resume.
Phase 3 - more problems as plug-ins: 2-club (vs 2CCEDVS), split-only
(check the split rule used by Firbas et al. 2024 first). DONE. Planarization
checked and dropped (D62): future work, not in this paper.
Phase 4 - full evaluation and paper.

## Rules
- Fixed seeds; configs in files; results saved as CSV in `results/`.
- Never report a result without the baseline run on the same graphs.
- Keep code simple and modular: `src/heuristics/`, `src/exact/`,
  `src/generators/`, `src/rl/`, `experiments/`.
- NOTHING runs on the Mac laptop (it overheats): write and commit code there,
  then give me a copy-paste prompt for Claude Code on the Windows PC
  (inside WSL/Ubuntu, repo at ~/rl-vertex-splitting, RTX A4500). Long runs:
  nohup, live progress in a log file, resumable, results pushed back as CSV.
  Guide for the PC: RUN_ON_SERVER.md.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
