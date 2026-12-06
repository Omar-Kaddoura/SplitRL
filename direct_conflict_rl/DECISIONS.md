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

**N14. The contribution is RL only (2026-11-15, user decision).** The exact ILP
and local search are measuring tools and references, not contributions, and
are cited as standard methods from related problems (overlapping correlation
clustering). Claims: (1) learning beats the same game without learning, (2)
beats GHCEVS / best-of-N GHCEVS, (3) gap to the optimum where proven, (4)
transfer from small training graphs to larger and unseen ones. Local search at
equal time is reported as context. The novelty check that matters is RL for
CEVS / cluster editing / correlation clustering, not the exact or local
search methods.

**N13. Implementation.** The state is a dense 0/1 adjacency matrix (numpy);
all candidate lists and features are recomputed from it after each step
(simple first; speed is measured in M0). A split keeps the id `v` for the
first copy and gives the second copy the next free id. `origin[x]` maps a copy
to its original vertex.

**N15. M0 result (2026-11-16; `results/m0_*.csv`, PC, 49 min, 0 errors). PASSED.**
(a) Validity: every episode passed the replay checker. (b) Completeness: best
play of the game = exact optimum on all 232 searched tiny graphs (gap 0; none
below the optimum); 5 seven-vertex graphs hit the search limit (unchecked); 46
of the optimal game solutions use a split. The rules N5-N9 lose nothing on
small graphs, so no change before training. (c) Reference numbers (20
vertices, % above optimum): greedy conflict player 0-20% (dense ER worst),
best of 6 greedy 0-10%, GHCEVS 21-161%, random 79-2400%. Consequence: the game's
greedy rule alone beats GHCEVS by far, so "learned beats GHCEVS" proves
little; the main test is learned vs greedy in the same game (claim 1 of
N14). Random play rarely finishes even with 5m steps: the budget rule is
needed. 0.2-0.6 ms per step at 20-40 vertices.

**N16. M1 setup (2026-11-16, before any run).** Network and training as in
METHODOLOGY.md (3 rounds, 64 wide, dueling, 3-step double DQN, gamma 1,
reward -1/m). Training graphs: 10-15 vertices, ER p 0.2-0.6, planted (noise
0-0.15 / 0-0.1), BA m 2-3, WS k 4; 60 min on the PC (`configs/m1.json`,
`scripts/m1.sh`). Validation 60 graphs (seed 10000), test 100 graphs (seed
20000), optimum known for all. The best checkpoint by validation gap is tested.
Pass: learned gap < half of random's, learned gap <= greedy's, and per graph
wins >= losses against greedy. Endpoint features of add/delete candidates are
put in min/max order, because a < b depends on vertex ids (found by the
relabelling test).

**N16 result (2026-11-16; `results/m1_*`, PC, 60 min). M1 PASSED.** Test (100
graphs, 10-15 vertices, all optima proven): learned 0.63% above the optimum,
94 optimal; greedy 7.18% (41 optimal), best of 6 greedy 3.11%, GHCEVS 69.1%.
Per graph vs greedy 57 wins / 43 ties / 0 losses; vs best of 6 greedy
27 / 71 / 2. ER is the hardest family (2.25%); BA and planted 0.00%. 4 ms per
graph. Validation flat at 0.3-0.4% after about 35 min.

**What "from scratch" means here (2026-11-27, noted for the paper).** Training
is tabula rasa model-free RL: random initial weights, epsilon-random
exploration, no demonstrations, no greedy / GHCEVS / ILP data in the loss, and
every episode starts from the original graph. Domain knowledge enters through
(1) the game rules (only conflict-local candidates, locks N6, budget N8) and
(2) hand-made candidate features, among them `dconf` (change in conflict
triples), the greedy player's own signal. The ILP optimum is used only to pick
the checkpoint on a separate validation set. Wording for the paper: "deep RL
from random initialisation, with no demonstrations or heuristic initial
solutions, in a conflict-restricted action space." A later ablation without
the heuristic features would show how much `dconf` carries.

**N17. M2 setup (2026-11-27, user decision, before any run).**
(a) **Main test changed: learned vs greedy, not vs GHCEVS.** METHODOLOGY's
M2 said "learned vs GHCEVS"; that predates N15, which showed the game's greedy
player alone beats GHCEVS by far. Following N14 the go / no-go test is the
learned player vs the greedy player in the same game, paired per graph. Pass:
learned gap <= greedy's, wins > losses vs greedy, sign test p < 0.05. Best of 6
greedy and GHCEVS are reported, not required.
(b) **Fresh start vs start from M1: run both, keep them apart (flagged by the
user as possibly decisive later).** Three arms on the same validation and test
graphs:
- `m2_zeroshot`: the M1 network as it is, no training (pure size transfer
  10-15 -> 20-40 vertices; first evidence for claim 4 of N14).
- `m2_fresh`: random weights, 180 min. This is the clean "RL from scratch at
  this size" result and the arm the go / no-go decision rests on.
- `m2_warm`: the M1 network weights (fresh optimizer, fresh replay, same
  epsilon schedule and settings), 180 min. Only the starting point differs
  from `m2_fresh`. Its compute is 180 min + the 60 min of M1; report it so.
Why it matters: if warm reaches fresh's quality much sooner (or ends better),
training small then fine-tuning larger is a cheap way to scale to big graphs
(a size curriculum), which changes how M3 and any larger runs are done. If it
is no better, larger sizes need their own training and the cost grows with
size. If zero-shot already beats greedy, the network transfers without
retraining. The decision for M3 is made from `results/m2_compare.md`
(curves side by side, minutes until each arm matches greedy, paired
warm vs fresh per test graph). Go / no-go is decided on `m2_fresh`; if only
`m2_warm` passes, M2 counts as passed with warm start as part of the method,
and the paper says so.
(c) **Gaps where the optimum is not proven.** At 20-40 vertices the ILP may not
finish (M0 only solved up to 20). ILP limit 60 s per graph (listing included),
1M candidate clusters. Reference cost = the proven optimum, else the best cost
known (ILP incumbent and every player on that graph, the learned one included
on the test set; on validation the ILP incumbent and the best of the greedy and
random runs). The number of proven graphs and gaps on the proven subset are
reported separately. The pass test (a) uses per-graph costs only, so it does
not depend on the reference.
(d) **Everything else as M1:** same four families and parameter ranges (only
n changes, 20-40), same network and DQN settings; 60 validation graphs (seed
10000), 100 test graphs (seed 20000), evaluation every 10 min, best checkpoint
by validation gap. Evaluation time no longer counts as training time (it is
larger at 40 vertices and would otherwise differ between arms), and a
minute-0 evaluation is logged so the warm arm's starting point is on the curve.
Code: `experiments/train.py` (was `train_m1.py`; M1 behaviour unchanged apart
from the two timing points above), `configs/m2.json`,
`experiments/m2_compare.py`, `scripts/m2.sh` (about 7-8 h, GPU; graph sets
cached in `checkpoints/sets/`).

**N17 result (2026-11-27; `results/m2_*`, `results/m2_compare.md`, PC, 7.2 h). M2
PASSED, and warm start is decisively better.** Test: 100 graphs, 20-40
vertices, optimum proven for 88. Gaps on the proven 88 (same reference for
every arm): warm 1.44%, zero-shot 4.12%, fresh 4.14%, greedy 8.18%, best of 6
greedy 5.69%, GHCEVS 56.4%. Per graph:
- vs greedy: fresh 65/10/25 (p 3e-5, passes), zero-shot 65/10/25, warm 87/11/2.
- vs best of 6 greedy: fresh 47/17/36 (p 0.27, not significant), zero-shot
  45/21/34 (p 0.26), warm 70/27/3 (p < 1e-4).
- vs GHCEVS: fresh 97/0/3, zero-shot 99/0/1, warm 100/0/0.
- warm vs fresh 64/29/7 (p < 1e-4); fresh vs zero-shot 34/26/40 (p 0.56);
  warm vs zero-shot 52/38/10.
Validation: fresh starts at 119%, matches greedy only at 160 min, best 4.99%
at 170 min, noisy (13% at 120 min) and still falling at the end; it sometimes
hits the budget rule (trunc 1-3 of 60). Warm starts at 5.6% (already below
greedy's 7.95% at minute 0), about 0% from 90 min (best -0.83%: below the
ILP incumbent on unproven graphs), never truncated. Fresh is weak on ER
(22.1% vs greedy 10.8%, test, best-known reference); warm is best on every
family (BA 0.72%, ER 2.46%, planted 1.82%, WS 0.51%).
Conclusions: (1) Go for M3. (2) The M1 network transfers in size without
retraining (zero-shot = 180 min of fresh training). (3) A size curriculum
(train small, fine-tune larger) is the scaling plan unless shown otherwise.
Open: whether fresh catches up with more time (curve not converged); warm
also had M1's 60 min and took more steps in its 180 min (3.3M vs 2.3M,
shorter episodes). Fairer check: fresh for 240+ min, or compare at equal
steps. The PC had no git identity, so the run's own push failed; the results
were committed by hand (8a8d3ed).

**N18. One RL framework for three vertex-splitting problems (2026-11-27, user
decision).** Scope and selling point: one agent design (game core, network,
DQN, training settings) that solves CEVS, split-only clustering and 2-club
clustering, where only a small problem plug-in changes. It is the mirror image
of Li et al. 2025 (IEEE TNNLS, multicut by edge contraction, the graph
shrinks): here the graph grows by vertex splitting. Planarization stays future
work (old D62); this replaces old D62's "overlapping clustering only" with the
same three problems, now in the direct game.
*Design.* `game.py` = shared core (state with copies, step, budget rule,
candidates and their 10 features, network input). A plug-in (`env.py` for
CEVS, `problems.py` for the others) defines only: the operation types, what a
conflict is, which operations are candidates (always conflict-local), how a
split divides the neighbours, and how the budget rule completes a solution.

| plug-in | target | operations | conflict | budget rule | baseline / exact |
|---|---|---|---|---|---|
| cevs | disjoint cliques | add, del, split (exclusive) | induced path u-v-w | delete non-clique parts | GHCEVS / cover ILP |
| splitonly | disjoint cliques (clique cover) | split (inclusive) | induced path u-v-w | greedy clique cover | greedy clique cover / clique ILP |
| twoclub | disjoint 2-clubs | del, split (exclusive) | pair at distance exactly 3 | delete non-2-club parts | 2CCEDVS / none (best known) |

The CEVS plug-in is identical to the game before the refactor (test against a
frozen copy, `tests/legacy_cevs_env.py`), so M1 / M2 networks stay valid.
Changes in conflicts per candidate: closed form for CEVS, exact batched
recount for the others (both tested against the actual step).
*Found while building (Mac, tiny graphs only, user allowed):*
(a) Split-only with one inclusive rule (neighbours on u's side that touch
the other side stay with both copies) lost optimality (game 6, optimum 5 on a
7-vertex graph). Fix: two split rules per (v, u), exclusive and shared
(`SPLIT_VARIANTS`, the rule is candidate feature 9). After the fix best play =
clique-ILP optimum on 37/37 tiny graphs.
(b) 2-club: first every edge of a non-2-club component was a delete
candidate; restricted to edges on a shortest path of a conflict pair and
splits of vertices inside such a path (conflict-local, as CEVS). Best play =
brute-force optimum on 160/160 tiny graphs (both split rules tried, reach 1
kept = the CEVS rule; only 2 of the optimal solutions use a split on such
small graphs).
(c) The in-game greedy is weak for 2-club (about 226% above the best known on
10-15 vertices; 2CCEDVS 2.5%) and counting all far pairs is worse (270%):
fixing a 2-club conflict usually needs a few moves that first make distances
worse, which a one-step rule cannot see. So for 2-club the meaningful test is
learned vs 2CCEDVS; learned vs greedy is only the ablation.
(d) Split-only: the in-game greedy is about 39% above the optimum while the
greedy clique cover is near-optimal on tiny graphs (0.3%); the optimum is often
about 0.9 x edges on sparse graphs, so the split-only budget is 2 x edges
(1 x cut greedy games short at 40 vertices).
*Runs (`scripts/n18.sh`, PC, about 5 h):* M0 for both new plug-ins (150 tiny
graphs: best play vs exact; validity of 1,000+ episodes incl. the budget rule);
M1 split-only and M1 2-club with exactly the CEVS M1 settings (10-15 vertices,
same families, network, 60 min; only problem and budget factor differ), from
random weights and from the CEVS M1 network (transfer between problems).
Pass per problem = the M1 rule (N16). Reported also vs the baseline heuristic.
Results: `results/n18_compare.md`.

*N18 result (2026-11-28, PC, commit 38274d5, `results/n18_compare.md`):* M0
passed for both plug-ins (split-only: best play = optimum on all 141 graphs the
ILP solved, 9 hit the limit; 2-club: 150/150; 360 episodes each on 10-15
vertices, none invalid). M1 passed for both, from both starts (100 test graphs,
10-15 vertices; gap to the best cost known):

| problem | start | learned | in-game greedy | baseline | learned vs baseline W/T/L |
|---|---|---|---|---|---|
| CEVS (N16) | random | 0.63% | 7.2% | GHCEVS 69% | 98/2/0 |
| split-only | random | 4.38% | 32.3% | greedy clique cover 1.05% | 5/59/36 |
| split-only | CEVS net | 2.80% | 32.3% | 1.05% | 4/68/28 |
| 2-club | random | 3.57% | 206% | 2CCEDVS 20.7% | 46/44/10 |
| 2-club | CEVS net | 2.83% | 207% | 21.0% | 55/35/10 |

Every run beats the in-game greedy (p < 0.001). 2-club beats its published
heuristic; split-only does not (the greedy clique cover is near-optimal at
this size). 2-club has no exact method: no proven optima. Starting from the
CEVS network learns much faster (split-only validation 5.8% after 5 min vs 58%
from random weights) and ends slightly better, but the per-graph difference at
60 min is not significant (split-only 24/61/15, p = 0.20; 2-club 15/69/16).

## N19: M3, the three problems on bigger graphs (2026-11-29, user decision)
The claim to test: where exact methods stop working, the framework beats the
problems' heuristics. User has about a week, so one fine-tune step instead of a
size ladder, and the three problems in parallel on the PC:
- start from the best network so far (CEVS: `m2_warm`; split-only and 2-club:
  the N18 from-CEVS runs); fine-tune 75 min at 50-100 vertices; test there
  (60 graphs); then that network as it is at 100-200 vertices (40 graphs).
- pass = the M2 rule; reported also vs the baseline, on the graphs without a
  proven optimum separately, and seconds per graph (learned vs baseline).
- changed for size (configs `m3_*.json`): ER p 0.05-0.15 (50-100) and 0.03-0.08
  (100-200) so the average degree stays about 4-15 (p 0.2-0.6 would give
  thousands of edges); replay 20,000 (memory: about 50 KB per state at 100
  vertices, three runs on 16 GB); 2 reference games per player (1 at 100-200);
  ILP 30 s, at most 200,000 cliques; the validation reference includes the
  baseline (2-club has no exact method).
*Speed fixes found while building (Mac, seconds-long checks, results identical
— all 31 tests pass, incl. CEVS identical to the frozen copy):* (a) integer
matrix products went through numpy's non-BLAS path; now float32 BLAS and
rounded back (exact below 2^24): split-only greedy game on 60 vertices 16 s ->
0.5 s, CEVS on 100 vertices 3.9 s -> 0.4 s. (b) split-only change in conflicts
by a closed form (only paths through the split vertex change; tested against
the recount on 20,292 candidates, 6,227 with the shared rule). (c) 2-club's
distance-3 recount on the GPU for big batches (same counts; tested on the CPU
path): one greedy game on 152 vertices took 18 s on the Mac CPU.
*Note:* on sparse graphs the CEVS ILP still proves optima at 150 vertices
(dry run: a 152-vertex graph in 3 s). Size alone does not make a graph
unsolvable; the claim must be stated on the graphs the ILP did not solve.
Run: `scripts/m3.sh`; results `results/m3_compare.md`.

*N19 result (2026-11-29, PC, 11.7 h, commit 840b5b4, `results/m3_compare.md`):*
CEVS beats GHCEVS on every graph (60/0/0 at 50-100, 40/0/0 at 100-200; gap
3.4% both). 2-club beats 2CCEDVS 38/1/21 (p = 0.04) at 50-100 and 24/0/16
(p = 0.27) at 100-200. Split-only loses to the greedy clique cover (1/11/48 and
0/2/38). Fine-tuning barely worked: 3 runs in parallel got only 40-80k steps in
75 min (M1: 1.6M), and for 2-club the best checkpoint was minute 0, so the
results are the small-graph networks generalising. Learned is 100-300x slower
than the heuristics. On sparse graphs the CEVS ILP still proved 88% of optima
at 100-200 vertices. Per family, the `planted` graphs were the worst case
(split-only 25-27%, 2-club 21% at 100-200): a fixed p_add makes big planted
graphs mostly noise.

## N20: one graph condition for all three problems (2026-11-30, user decision)
User: one RL framework that gets good results on all three problems before the
presentation (Thursday Dec 3), under any single condition, honestly reported.
*Evidence (Mac, seconds-long probes; scratch scripts, numbers in the chat):*
(a) Split-only: on sparse graphs the greedy clique cover is exactly optimal
(0.0% on ER/BA/WS at 40 vertices), so nothing can beat it there. On
overlapping clusters with missing in-cluster edges it is 4-9% above the optimum
(25-60 vertices), and the clique ILP starts failing (3/8 unsolved in 5 s at 25
vertices with heavy overlap).
(b) Why RL lost on split-only: the in-game greedy is 2x the optimum on such
graphs and adding clique-peeling split rules did not change one greedy choice.
The cause is the signal, not the move set: fixing a cluster with one missing
edge needs splits that first add conflicts (same trap as 2-club, where RL went
from 206% to 3%). RL can learn that (2.8% at 10-15 vertices) but at 50-200 it
was trained on other graphs with too few steps.
(c) CEVS on overlapping clusters: the cover ILP proves 0/6 optima at 25
vertices (heavy overlap) and 1/5 at 40 within 5-8 s; GHCEVS is about 2.5x the
in-game greedy. 2-club: heavy overlap makes the whole graph one 2-club (no
conflicts), so overlap must stay moderate; at 40-60 vertices there are 80-500
distance-3 pairs.
*Decision:*
- Condition (all three problems): planted overlapping clusters, size 5-10,
  overlap 0.2-0.4 (2 memberships), 10-20% of in-cluster edges missing, noise
  scaled to 0.5-1.5 noise edges per vertex (`noise_deg`, new generator option;
  a fixed p_add makes big graphs mostly noise). This is the setting vertex
  splitting is meant for (vertices in several clusters). Train 240 min at 30-60
  vertices from the M3 networks; test at 30-60 (100 graphs) and at 60-120 (50
  graphs, not trained at that size).
- Split-only plug-in: a safe reduction rule (framework hook `reduce()`, a
  no-op for CEVS and 2-club, which stay identical). An edge (v, x) in no
  triangle is a cluster {v, x} of its own in every solution: a bigger clique
  through v and x would hold a common neighbour. So while such an edge exists
  and deg(v) >= 2, v is split anchored at x (rule 0: v keeps only x). Proof that
  this keeps optimal play: in any clique cover of the current graph H, {v, x} is
  a clique of its own and v is in >= 2 cliques; giving that clique to the copy
  and the others to v maps covers of H with cost c to covers of the new graph H'
  with cost c - 1, and merging the two copies maps back with +1, so
  opt(H) = opt(H') + 1. Checked: best play with it = best play without it =
  clique-ILP optimum on 37/37 solvable tiny graphs; the M0 re-check runs on the
  PC first. On the target graphs 55-60% of all operations are forced, so the
  agent makes about 85-130 decisions per game instead of 185-320. Forced
  operations are charged in the reward of the move that triggered them (those
  before the first move are in k but in no reward); `best_game_cost` now
  minimises total cost.
- Test-time sampling, all problems: best of the greedy run and k runs that
  sample moves with probability ~ exp(Q / (0.5 / m)) (temperature of half an
  operation, since Q = -(remaining cost) / m). k = 8 at 30-60, 4 at 60-120.
  Reported next to the single run, with its time.
- Fair time for split-only: the clique cover has a randomised best-of-N;
  it gets the same seconds per graph as learned best-of-k (at most 30 s) and is
  reported. GHCEVS and 2CCEDVS are deterministic (one run).
- Speed: BLAS pinned to 1 thread per process, torch threads 2 (the likely cause
  of M3's load 12), 3 runs in parallel if >= 8 cores.
*Expectations (said to the user):* CEVS should win clearly (GHCEVS is weak,
the ILP fails). 2-club likely wins (it did on planted graphs at 50-100).
Split-only is uncertain: it must get below the cover's ~5%, and against the
randomised cover at equal time it will probably not win.
Run: `scripts/n20.sh` (about 6 h); results `results/n20_compare.md`.

*N20 result (2026-12-01, PC, commit 78823cd, `results/n20_compare.md`):* on
overlapping-cluster graphs CEVS beats GHCEVS 100/0/0 at 30-60 (gap 1.7% vs
184%) and 49/0/1 at 60-120 (9.4%, best-of-5 6.2%, vs 181%); the cover ILP did
not solve 52/100 and 40/50 of those graphs. 2-club beats 2CCEDVS 85/5/10 at
30-60 (2.1% vs 37.6%) and 36/2/12 at 60-120 (2.8% vs 18.6%). Split-only loses
0/0/100 and 0/0/50 (27.6% / 30.4% vs the cover's 4.2% / 3.7%): validation
dropped from 124% to 33% in 15 min, then stayed near 30% for 4 h; the safe
reduction did not fix it. CEVS at 60-120 only ties the in-game greedy
(24/3/23). Script bug: `nproc` honours OMP_NUM_THREADS=1, so it ran 2 runs at a
time instead of 3 (12 h). Name: the agent is called **SplitRL** (user,
2026-12-01).

## N21: SplitRL on bigger overlapping-cluster graphs (2026-12-01, user decision)
CEVS and 2-club only (the problems where SplitRL wins). Same condition as N20;
train 210 min at 60-120 vertices from the N20 networks (eps from 0.15, replay
40000); test 50 graphs at 60-120 (best of 1 + 4 sampled runs) and 30 graphs at
120-200 without training at that size (best of 1 + 2). Goal: close the CEVS
tie with the in-game greedy at 60-120 and show the wins at 120-200. The 2-club
GPU count now falls back to the CPU if the GPU runs out of memory (two runs
share it). `n20_compare.py` takes --prefix/--problems/--sizes (output for N20
unchanged apart from headings). Run: `scripts/n21.sh` (about 8 h).

## N22: SplitRL on real-world graphs (2026-12-01, user decision)
Until now every test graph was synthetic; the user needs real data. Zero-shot
test (no training on these graphs): the PACE 2021 Cluster Editing exact-track
instances with 20-120 vertices (55 graphs; built from real data: 52
action-sequence similarity graphs and 3 from the Jena set; downloaded by
`../ghcevs_improvement/scripts/get_pace2021.sh`, not in git) and four classic
social networks shipped with networkx (karate club 34/78, Les Miserables
77/254, Florentine families 15/20, Davis southern women 32/89). For CEVS,
2-club and split-only: exact method (60 s), the problem's heuristic, the
in-game greedy, SplitRL and SplitRL best of 1 + 4 sampled runs; every SplitRL
episode is checked by `verify_episode`. Expectations (Mac check on 4 PACE
graphs): these graphs are much denser (density up to 0.7) than the training
graphs; the CEVS ILP already fails at 30-40 vertices and GHCEVS is far worse
than the in-game greedy (146 vs 85, 448 vs 123 edits), so CEVS looks
promising; for 2-club the dense graphs are nearly 2-clubs and 2CCEDVS is
strong (18-30 edits vs the greedy's 135-403), the hardest case. PACE graphs
with 121-200 vertices (up to 13,000 edges) are left out for time. Run:
`scripts/real.sh` (N20 networks; again with TAG=n21 after N21).

### N22 run note (2026-12-04)
First run (TAG=n21): CEVS finished (59 graphs, ILP proved 10) but was not pushed yet; 2-club crashed twice with
`torch.AcceleratorError: CUDA error: out of memory` in `far_pair_counts` (the N21 fallback only caught
`torch.cuda.OutOfMemoryError`; dense real graphs give large candidate batches); split-only still running after
2.6 days (its in-game greedy alone took 9 h on the dense PACE graphs). Fix: the GPU distance-3 count now runs in
chunks of at most FAR_CHUNK_BYTES (500 MB) and falls back to the CPU on any out-of-memory error, per chunk
(test: chunked count = numpy count). Decision: stop split-only on real graphs (it loses on synthetic graphs
already, and it does not finish), keep CEVS, rerun 2-club alone with best of 1 + 2.

## N23: fine-tune SplitRL on half of the real graphs (2026-12-05, user decision)
N22 result (CEVS, N21 network, 59 real graphs): SplitRL best of 1 + 4 is 89.0% above the best known, GHCEVS 153.6%,
the in-game greedy 15.5%; SplitRL vs GHCEVS 33/1/25 (p=0.36): no transfer from the synthetic graphs (the real
graphs are dense and need ~1000-2000 edits). Decision: fine-tune the N21 CEVS network on half of the PACE graphs and
test on the other half (the fair test of "trained for real-like graphs").
- Split (experiments/pace.py): the 55 PACE exact-track graphs with 20-120 vertices in (n, m, file) order alternate
  test, train: 27 train, 28 test, same sizes in both. The 4 social networks are test graphs (32 test graphs in all).
- Training (configs/n23_cevs_pace.json): 240 min from checkpoints/n21_cevs/best.pt on the train half, each episode
  a random induced subgraph keeping 70-100% of the vertices (more variety from 27 graphs); eps 0.1 -> 0.05,
  replay 15000 (dense states), validation 8 graphs from the train half (checkpoint choice only); no synthetic test.
- Test: experiments.real_eval --split test (best of 1 + 4, as N22), experiments.n23_compare against the N21
  network's N22 rows on the same graphs; reference = proven optimum, else best known in either run.
- Pass: fine-tuned SplitRL beats GHCEVS on the held-out graphs (sign test p < 0.05). Stretch: it beats the in-game
  greedy (9.8% on these 32 graphs; the N21 network: 84.7%).
- Script: scripts/n23.sh (about 7 h; can run next to the 2-club real-data run).

## N24: SplitRL learns to improve a greedy by rollouts, on the real graphs (2026-12-06, user request)
The user needs good results on real data ("any method", overnight, try another way when results are bad).
N23 (DQN fine-tuning on the train half) got worse while training (VAL gap 156% at 0 min, 94% at 30 min, 269% at
150 min, greedy 19.2%; every validation game hit the budget); paused at 150 min (resumable from
checkpoints/n23_cevs_pace/last.pt). All choices below use the train half only; the test half is played once.
- Probe (14 crops of 20-60 vertices of train graphs): one-step rollout = try the 4 best moves of each type (most
  conflicts removed), finish each try with the deterministic in-game greedy, play the cheapest. Beat the greedy and
  the randomised greedy best of 8 on 14/14 crops (mean gap to the best of the three: rollout 0.0%, greedy best of 8
  5.3%, greedy 7.1%). The gain comes from 2-15 moves per game where a move other than the greedy one pays off later
  (tie-breaking almost never). The rollout costs one greedy game per candidate per step: too slow on real graphs, so
  a network learns its choice: approximate policy iteration (Bertsekas' rollout; Lagoudakis & Parr).
- Game `cevs_top` (problems.CEVSTop): CEVS with the move list cut to the 4 best moves per type (add / delete / split)
  by conflicts removed, ties by index. Rules, costs and checks are CEVS's (verify handles it as cevs); the move of
  any greedy that ranks by conflicts removed plus a per-type penalty is on the list (tests/test_n24.py).
- First attempt (in-game greedy as the base player of the rollouts; 10,095 labelled states): the network's move was
  no better than the greedy move on held-out states (regret 8.8 vs 7.9 operations). Cause: the labels are dominated
  by rare outliers of hundreds of operations. On dense real graphs the in-game greedy itself chains additions /
  splits until the budget rule (exact055: 120 vertices, 3723 edges, greedy cost 4923 after 3723 steps and ~1800
  vertex copies; the in-game greedy hits the budget on 8 of the 20 train graphs with >= 50 vertices; in N22 the
  in-game greedy was >= 0.9 m on 12 of the 30 PACE graphs with >= 70 vertices, where the ILP proves nothing and
  GHCEVS ~ m, so "best known" there is weak).
- Base player = in-game greedy with an add penalty (policies.BiasedGreedyPolicy: lowest dconf / n0 + bias[type]),
  tuned on the 27 train graphs (total cost): add .05 21830 (1 budget hit), .1 17383 (none), .2 17839, .3 18850,
  add .1 + split .05 18040 (1); on the 20 train graphs with >= 50 vertices: in-game greedy 26917 (8 budget hits),
  add .1 16631. Chosen: add penalty 0.1. It is worse than the in-game greedy on some small graphs (e.g. 101 vs 85):
  where to add is exactly what a learned player can decide per state.
- Labels (experiments/n24_data.py, api.py): states of games of the randomised base player (random ties, 15% random
  list moves) on random induced subgraphs of the 21 data graphs (9 processes 20-70 vertices, 6 processes 70-120,
  35 min: 7,018 states); every listed move labelled with its rollout cost (move + deterministic base player to the
  end). The base move is not the best one in 41.6% of the states.
- Network: the same QNet (64, 3 rounds) from random weights; loss Huber(centred Q*m, centred -cost) per state with
  costs capped at best + 30 (api.centred_loss). Held-out states after 30 epochs: network move best 67.0% (base move
  59.2%), better than the base move in 13.5% of the states, worse in 6.0%.
- Player (api.act): leaves the base move only for a predicted gain above delta operations (conservative policy
  improvement); best of k samples ~ exp(score / temp), temp 1 operation (fixed, not tuned).
- Choice on the 6 validation graphs of the train half (experiments/n24_select.py, one game each): checkpoint
  (epoch 10/20/30) x delta (0, 1, 2, 4, 8) by the mean per-graph cost / base cost (every graph counts the same, as the
  test's gaps; the first rule, total cost, was dominated by the largest graph and was replaced before any test run).
  Round 1: epoch 20, delta 0: mean 0.905 of the base cost, better than the base player on 6/6 validation graphs
  (total 3998 vs base 4408, base best of 5 4277, in-game greedy 7667).
- Round 2: states from games of the chosen round-1 player, same labels; train on both rounds; choose again; keep
  the round with the lower validation score.
- Test once (experiments/n24_eval.py, every game a separate job on one CPU core): the 32 held-out graphs of N23 (28
  test-half PACE graphs + 4 social networks); players: GHCEVS, in-game greedy (and best of 5), base player (and best
  of 5 / 10 / same time as SplitRL best of 10), N21 SplitRL best of 5 (N22 rows), SplitRL N24 one run and best of
  5 / 10; ILP from N22 (60 s). Reference: proven optimum, else best known.
- Scripts: scripts/n24.sh (first attempt), scripts/n24_night2.sh + n24_night3.sh (the run with the base player).
- Round 2 (8,210 more states from games of the round-1 player; 14,428 training states): held-out states, network
  move better than the base move in 14.1%, worse in 6.5%; validation: epoch 10, delta 0, mean 0.892 of the base cost
  (5/1 graphs better); chosen over round 1 (0.905). It still chains additions on the largest validation graph for
  some other checkpoints / margins (e.g. 5574 or 6898 vs base 1999), not for the chosen one (1701).
- TEST (32 held-out graphs, once; results/n24.md, results/n24_test.csv): mean gap to the reference (7 proven optima):
  GHCEVS 188.5%, in-game greedy 23.6% (best of 5 with random ties 6.7%), N21 SplitRL best of 5 105.0%, base 13.2%
  (best of 10 10.4%, same time as SplitRL best of 10 10.1%), SplitRL N24 one run 7.9%, best of 5 6.9%, best of 10 6.0%.
  Per graph (W/T/L, sign test): one run vs GHCEVS 30/2/0 (p=2e-9), vs base 22/1/9 (p=0.029), vs in-game greedy
  19/0/13 (p=0.38); best of 10 vs base best of 10 21/1/10 (p=0.071), vs base same time 20/2/10 (p=0.099), vs N21
  best of 5 23/3/6 (p=0.0023), vs in-game greedy best of 5 14/1/17 (p=0.72). Total cost: greedy best of 5 15485,
  base best of 10 15790, SplitRL best of 10 15916, one run 16241, in-game greedy 20603, GHCEVS 35992. One SplitRL
  run takes 7.9 s per graph on one core (base 14.0 s, in-game greedy 16.5 s). No invalid episode.
  Reading: SplitRL N24 beats the published heuristic on every graph that is not a tie and clearly improves the
  greedy it learned from, but the in-game greedy with random ties and restarts is as good per graph (its restarts
  escape the addition chains). Next (N24 v2): labels from the cheaper of two finishing players (in-game greedy and
  base; parallel rollout), so the learned player improves on both.
- Same number of runs (from results/n24_test.csv, no new runs): the cheaper of greedy best of 5 and base best of 5
  (10 runs of two simple players) has mean gap 5.93% and total 15205; SplitRL N24 best of 10: 5.99%, 15916; per graph
  13/1/18 (p=0.47). So on these real graphs the learned player is at the level of the best simple multi-start
  heuristics, not above them; it is far above the published GHCEVS and the N21 network.
- N24 v2 (scripts/n24_v2.sh): labels = the cheaper finish of the base player and the in-game greedy (parallel
  rollout; the greedy finish stops as soon as it cannot win, api.run_capped). Round 1 (5,415 states): held-out
  states, network move better than the base move in 7.7%, worse in 7.2%; validation 0.998 of the base cost (v1:
  0.892). Round 2 (3,387 states from games of the round-1 v2 player; 8,339 training states): held-out, better than the base move in 10.8%, worse in 5.2%; validation 0.903. v1 (0.892) stays the final network, so the test graphs were used once only (v2 was not tested). The v1 test ran with the in-game greedy best of 5 (commit 79c09a7); n24_eval.py now also plays greedy best of 10 and the 5 + 5 mix.

## N25: is SplitRL useful where the greedy breaks down? (2026-12-06, user request)
The user asks whether SplitRL helps on big dense graphs, where the in-game greedy chains additions until the budget
rule (N24). Test only, no training, no choices: the N24 network (checkpoints/n24_api, as tested in N24) on 5 big
dense PACE graphs, all bigger than any training graph (training: <= 120 vertices): exact059 (121 vertices, 30% of
pairs are edges), exact064 (129, 47%), exact068 (139, 47%), exact074 (140, 57%), exact087 (160, 72%)
(experiments/pace.py DENSE; picked by size and density before any run). Players and rules as the N24 test
(experiments/n24_eval.py --set dense): GHCEVS, in-game greedy 1 run and best of 10, base greedy, SplitRL 1 run and
best of 10. No ILP (too big): reference = best known. Only 5 graphs: a look, not a significance test.
Run: scripts/n25.sh -> results/n24_dense.md. Two steps, each pushed: SplitRL + base greedy + GHCEVS first (quick),
then the slow in-game greedy, merged into the same tables (n24_eval.py --only quick / greedy).
