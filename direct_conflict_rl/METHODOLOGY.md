# Methodology: Direct Conflict-Resolution RL

Revised 2026-11-15 after a review of the first draft (2026-11-06). What changed
and why is in `DECISIONS.md` (N5-N12). The code in `src/direct_conflict_rl/`
follows this file.

## Research question

Can an RL policy that starts from the original, unedited graph produce a
lower-cost CEVS solution than a hand-designed constructive heuristic (GHCEVS)
by choosing better add, delete and split operations?

The objective is the number of unit-cost operations:

\[
k = \#\text{edge additions} + \#\text{edge deletions} + \#\text{vertex splits}.
\]

## The game (one episode)

1. Start with the original graph.
2. List the legal operations induced by the current conflict triples
   `(u, v, w)` (`uv`, `vw` edges, `uw` not an edge).
3. The policy picks one operation. It is applied and costs 1 (reward `-1`).
4. Stop when no conflict triple is left: the graph is a disjoint union of
   cliques, and the return is `-k`.
5. If the budget runs out first, the budget rule below finishes the episode.

### Candidate operations

| Operation | Legal when |
|---|---|
| `add(u, w)` | `u`, `w` are not adjacent and have a common neighbour |
| `del(u, v)` | `uv` is an edge that lies in a conflict triple |
| `split(v, u)` | `u` is a neighbour of `v`, and `v` has a neighbour outside `N[u]` |

`split(v, u)` uses the GHCEVS split rule with `u` as the anchor: the first copy
of `v` keeps `N[u] ∩ N(v)`, the second copy gets the rest of `N(v)`. The third
vertex `w` of a triple does not change this partition, so all triples
`(u, v, ·)` give the same split and are one candidate (N5). The policy
learns when, where and with which anchor to split; learning the partition
itself stays deferred (N4).

All GHCEVS moves are among the candidates, so the policy can in principle copy
the heuristic and then improve on it.

### Rules that keep every episode valid and finite

- **Direction lock (N6).** Once a pair of original vertices has had an add, no
  edge between their copies may be deleted; once it has had a delete, no edge
  between their copies may be added. An optimal solution never does both to
  one pair, so nothing is lost, and add/delete cycles are impossible.
- **Copies stay apart (N7).** Two copies of one vertex are never adjacent and
  never share a neighbour. So no final cluster contains a vertex twice.
- **Candidates come from conflicts only (N9).** No operation touches a
  component that is already a clique, and components are never merged.
- **Budget rule (N8).** The agent may choose at most `m` operations (`m` =
  number of original edges; deleting every edge already costs `m`). If
  conflicts remain then, every component that is not a clique is dissolved
  (all its edges deleted) and each deletion is charged. Every episode
  therefore ends in a valid solution, and the return is always minus its true
  cost. There is no separate failure penalty.

A split is always legal while a conflict exists, so the agent is never stuck.

## State and observation

The state is: the current graph with its copies, the map copy → original
vertex, the direction locks, and the number of operations used. This decides
all future legal operations (it is Markov).

The network sees, derived from the state only (never from a GHCEVS
clustering):

- per vertex: degree, conflict triples centred at it and ending at it, share
  of its neighbour pairs in conflict, whether it has copies, whether isolated;
- per candidate: operation type, the exact change in the number of conflict
  triples, common neighbours, private neighbours of each endpoint, degrees,
  for a split the share of adjacent pairs across the two sides, copy flags,
  lock flag;
- global: vertices and edges relative to the start, conflicts relative to the
  start, share of the budget used, splits so far.

## Reward and value

Reward `-1` per chosen operation, minus the forced deletions if the budget rule
fires; `gamma = 1`. Maximising the return is exactly minimising the cost of the
solution the episode ends with. The action value is the expected negative
number of remaining operations; it is learned by temporal-difference updates.

## Policy network and training (checkpoint M1, N16)

Code: `src/direct_conflict_rl/model.py`, `dqn.py`, `experiments/train.py`.

1. **Vertex encoder:** the 6 vertex features go through one linear layer
   (64 numbers per vertex).
2. **Message passing, 3 rounds:** each vertex averages its neighbours' vectors
   and combines them with its own (residual connection + layer norm). After 3
   rounds a vertex "knows" its neighbourhood up to 3 hops.
3. **Graph summary:** mean of all vertex vectors + the 5 global features.
4. **Candidate scorer:** for an operation on vertices `a`, `b`: the two vertex
   vectors combined symmetrically (`h_a + h_b`, `h_a * h_b`), the split vertex's
   vector again for a split (a split is not symmetric), the operation type and
   the 10 candidate features, and the graph summary go through a 3-layer MLP.
5. **Dueling head:** Q = value of the state + advantage of the operation
   (centred per graph). The agent plays the operation with the highest Q.

No vertex ids enter the network (tested: relabelling a graph gives the same
Q-values). Training: n-step (3) double DQN, gamma = 1, reward `-1/m` per
operation (m = original edges), replay memory, epsilon 0.3 to 0.05 (a random
move picks a type, then a candidate), 16 graphs played in parallel, fresh
graphs every episode.

## Checkpoints (confirm each before the next)

- **M0 – the game is right.** (a) Validity: every episode replays legally in an
  independent checker, ends in a cluster graph, costs exactly its number of
  operations, and never costs less than the lower bound of its own clusters.
  (b) Completeness: on all graphs with ≤ 6 vertices (plus random 7-vertex
  graphs), best possible play of the game equals the exact optimum. If it does
  not, the split rule or a lock is too strict and is fixed before any training.
  (c) Reference numbers: random and greedy players in the game, GHCEVS and the
  optimum on small graphs; how often the budget rule fires; ms per step.
- **M1 – it learns at all.** Tiny graphs (10-15 vertices, optimum known): the
  learned player beats the random player clearly and is at least as good as the
  greedy conflict player.
- **M2 – go / no-go.** 20-40 vertices: learned vs the greedy conflict player,
  paired per graph (N17; GHCEVS reported). If it is not better, stop and
  rethink. Run from random weights and, separately, from the M1 network, plus
  the M1 network untrained (zero-shot), to learn whether training small and
  fine-tuning larger is the way to scale.
- **M3 – generalisation.** Larger and unseen graph types.

## Evaluation

All solvers start independently from the same original test graph. The cost is
the number of operations, so an "equal operation budget" has no meaning here;
the fair comparisons are:

1. **One run each:** learned policy (no exploration) vs GHCEVS.
2. **Equal number of runs:** best of N sampled episodes vs best of N
   randomised GHCEVS runs.
3. **Equal wall-clock time:** best solution each finds in the same time.

The contribution is the RL method only (N14). The claims, in order:

1. **Learning works:** the learned policy beats the same game without
   learning (greedy conflict player, random player). This is the ablation.
2. **It beats the published heuristic:** GHCEVS and best-of-N GHCEVS.
3. **Distance to the optimum** where the exact ILP proves one.
4. **Transfer:** trained on small graphs, tested on larger graphs and unseen
   graph types.

References, reported but not claimed against and not contributions: the exact
ILP (measuring tool) and the local search of the earlier project at equal
wall-clock time (context, so the comparison is not hidden). Both are presented
as standard methods from related problems (overlapping correlation
clustering: Bonchi et al. 2011 local search, Mashiach & Sharan 2024 integer
programming).

Report per graph, paired: total operations, split / add / delete counts,
forced deletions, runtime, and the cost of the final cluster family (the
cheapest cost with which those clusters can be reached; the difference to the
operation count is waste). Training, validation and test graphs are disjoint.

## Known risks

- **Small action gap.** Every operation costs 1 and episodes are long
  (roughly `k` steps), so a wrong choice changes the return by 1-2 out of
  hundreds. This is the main learning risk; M1 tests it early.
- **Fixed split rule.** The agent can clean up edges before a split so that the
  anchor rule gives the right partition, but cluster families in which no
  cluster has a vertex of its own may be out of reach. M0 (b) measures this.
- **Baseline strength.** The earlier project found GHCEVS 12-330% above the
  best known solutions and local search within about 0.4%. Beating GHCEVS is
  the claim; beating local search is not expected from a single constructive
  pass and is not claimed.
- **Large action space.** Up to all vertex pairs plus two splits per edge.

## Current non-claims

Until implemented and tested, this project does not claim that:

- the policy learns how to partition a split vertex's neighbours;
- RL finds an optimal solution;
- the old GHCEVS-initialised results validate this direct method;
- performance transfers to the 2-club or split-only problems.
