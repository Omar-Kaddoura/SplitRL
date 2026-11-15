# Decisions: Direct Conflict-Resolution RL

This file records decisions for the new methodology only. Historical decisions
for the GHCEVS-initialized improvement project remain in
`../ghcevs_improvement/DECISIONS.md` (cited here as "old D…").

**N1. Research question (2026-11-06).** The agent starts from the original
graph and directly chooses conflict-resolution operations. GHCEVS is an
independent baseline, not an initializer.

**N2. Initial action space (2026-11-06; split form replaced by N5).** Candidate
actions are edge addition, edge deletion, and conflict-contextual vertex
splitting. ~~A split is represented as `split(u, v, w)`.~~

**N3. Initial reward (2026-11-06; failure case replaced by N8).** Every
operation has reward `-1` and a successful episode ends when the graph has no
conflict triples. The intended return is the negative operation count.

**N4. Split partition scope (2026-11-06).** The first version uses a
deterministic conflict-based partition after the policy selects a split. The
policy learns when, where, and for which conflict to split; learning the
neighbour partition is deferred.

## Review of the first draft (2026-11-15)

**N5. A split is `split(v, u)`, not `split(u, v, w)`.** The fixed partition is
the GHCEVS rule (old D10/D11): the first copy keeps `N[u] ∩ N(v)`, the second
gets the rest. `w` only has to exist (a neighbour of `v` outside `N[u]`); it
does not change the partition. Keeping `w` would list the same split once per
triple: about `n·d²` candidates instead of at most `2m`, all duplicates. Both
anchors of a triple are offered, so GHCEVS's own choice (the endpoint with more
common neighbours) is always among the candidates.

**N6. Direction lock per pair of original vertices.** After an add between
copies of `a` and `b`, no edge between copies of `a` and `b` may be deleted;
after a delete, none may be added. Why: by the cost formula (old D18) only adds
and deletes change the number of edges between copies of `a` and `b`, so a
sequence that does both wastes operations; no optimal solution is excluded.
It also makes add/delete cycles impossible (old D9 saw GHCEVS cycle without
such a rule). The first draft only said "edit locks or equivalent history".

**N7. Copies stay apart** (old D12, now a rule of the game). An add is illegal
if it would make two copies of one original adjacent or give them a common
neighbour. Without it a final cluster can contain a vertex twice (not a
clustering), and the old project saw graphs grow without end.

**N8. Budget rule instead of a failure penalty.** The draft stopped at "a safety
limit" with "a failure penalty". Two problems: the penalty is an arbitrary
number that makes the return differ from the cost, and a failed episode has no
solution to report. Now: the agent may choose at most `budget_factor · m`
operations (default 1.0; deleting all `m` edges is always a solution of cost
`m`). If conflicts remain, every non-clique component is dissolved (all its
edges deleted, recorded as `fdel`, each charged). Every episode ends in a valid
solution and the return is exactly minus its cost.
Termination of the game without a budget is NOT proven. With N6 + N7 alone it
is false if adds may join components: on the path a-b-c-a' one can split b and
c, re-join the pieces with an add, and repeat forever, each round creating new
copies. N9 removes that loop; whether another one exists is measured in M0
(random play with the budget rule switched off).

**N9. Candidates come from conflict triples only.** `add(u, w)` needs a common
neighbour, `del(u, v)` needs the edge to lie in a conflict, a split needs a
conflict at `v`. So clique components are never touched and components never
merge. A split is always legal while a conflict exists: the agent is never
stuck with no legal move.

**N10. Checkpoint M0 has three parts** (`scripts/m0.sh`). (a) Validity: tests +
independent replay checker (`replay.py`). (b) Completeness
(`experiments/m0_completeness.py`): best play of the game (breadth-first search)
vs the exact optimum on all graphs with ≤ 6 vertices and 40 random 7-vertex
graphs. The draft had no such check; N4-N9 restrict the game, and a restricted
game may be unable to reach the optimum however well the agent learns.
(c) Reference numbers (`experiments/m0_rollouts.py`): random and greedy players,
GHCEVS, optimum, budget-rule rate, ms per step.
Pass: no validity error; gap 0 on (nearly) all tiny graphs, otherwise the
split rule is extended before training.

**N11. Evaluation.** "Equal operation budget" (draft, and H1 of the conceptual
framework) has no meaning: the cost *is* the number of operations. Comparisons
are one run each, equal number of runs (best of N), and equal wall-clock time.
The claim is against GHCEVS and best-of-N GHCEVS. The optimum and the old
project's local search are reported as references, not claimed against
(old results: GHCEVS 12-330% above best, local search about 0.4%).
"Success rate" is replaced by the budget-rule rate, since every episode now
ends in a valid solution. Two costs are reported: operations used, and the
cost of the final cluster family (old D18); the difference is waste.

**N12. Reused code** (`src/direct_conflict_rl/reused/`, copied 2026-11-15, only
imports changed): GHCEVS, the cover ILP and cost formula, the planted / ER / BA
/ WS generators. Not copied: the old RL environment, network, checkpoints,
results. LFR and PACE loaders are not copied yet.

**N13. Implementation.** The state is a dense 0/1 adjacency matrix (numpy);
all candidate lists and features are recomputed from it after each step
(simple first; speed is measured in M0). A split keeps the id `v` for the
first copy and gives the second copy the next free id. `origin[x]` maps a copy
to its original vertex.
