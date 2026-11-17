# Slide content (5 slides + 1 optional backup)

Each slide has the same role and layout pattern as the matching slide in `reference/LAYOUT_EXAMPLE.pdf`.
Text in quotes goes on the slide as written. "Notes" are speaker notes, which can go in the PDF notes or be left out.

---

## Slide 1: From Cluster Editing to Vertex Splitting
**Layout (as example slide 1):** title bar; a large bold centred research title; three columns (left box, centre diagram, right box); a full-width "Core Challenge" box at the bottom with a chevron flow and a one-line motivation.

**Title bar:** "From Cluster Editing to Vertex Splitting"

**Research title (large, bold, centred, 2 lines):**
"Learning Where to Split: Reinforcement-Learning-Guided Local Search for Overlapping Clustering by Vertex Splitting"

**Left box: "Cluster Editing (CE)"**
- Turn a graph into disjoint cliques (clusters) with the fewest edge additions and deletions
- Classic NP-hard clustering model (gene data, correlation clustering)
- Limit: every vertex ends in exactly **one** cluster

**Centre: diagram of one vertex split.** Use `assets/vertex_split_example.png`, or redraw it natively:
- Before: vertex **v** (orange) is shared by two triangles, {a, u, v} and {v, w, b}; the pair u–w is missing (dashed red line).
- After: v becomes **v₁** in {a, u, v₁} and **v₂** in {v₂, w, b}, giving two separate cliques.
- Small caption: "1 split instead of 2 edge deletions".

**Right box: "Vertex Splitting (CEVS)"**
- A vertex may be replaced by copies, one per group
- 3 operations, cost 1 each: add edge · delete edge · split vertex
- Models overlap: a protein in several complexes, a person in several communities
- The same operation is used for 2-clubs, planar drawings and circuits

**Bottom box: "The Core Challenge"**, a chevron flow of 4 boxes:
"Messy graph" ➜ "Choose WHERE to act (which vertex? split or edit?)" ➜ "Overlapping clusters" ➜ red box: "Do hand-made rules choose well?"

Below the flow, a small evidence chip: "Only published CEVS heuristic (GHCEVS): on average **73% more operations than the optimum**"

**Motivation line (bold, navy, centred):**
"Research motivation: Can a learned policy decide where to split and edit better than hand-designed rules, across clustering problems with splitting?"

**Notes:** Cluster editing forces one group per vertex. Splitting fixes that. The hard part is deciding where to split or edit, and the only published method is far from optimal.

---

## Slide 2: Literature Review: Evolution Toward the Research Gap
**Layout (as example slide 2):** title bar and one full-width figure. No other text.

**Title bar:** "Literature Review: Evolution Toward the Research Gap"

**Content:** `assets/slide2_literature_map.png`, full width under the title bar (a vector version is in `assets/slide2_literature_map.pdf`). Optional small caption bottom left: "40 papers in 4 themes · [n] = reference number · ★ = core paper · → = how this project uses it".

**Notes:** Read left to right. Theme 1 defines the problem, theme 2 shows splitting is used for many targets, theme 3 gives tools to measure quality, and theme 4 shows RL works for partitioning. Each theme leaves something open, and together they point to the gap.

---

## Slide 3: From Literature Convergence to the Research Gap
**Layout (as example slide 3):** a row of theme boxes (4 here instead of 3), each with key paper names, 3 bullets and a question pill; arrows down into a red RESEARCH GAP box; under it an evidence strip; at the bottom a chevron flow of the proposed approach with one tagline.

**Title bar:** "From Literature Convergence to the Research Gap"

**Box 1 (blue): "Editing + Splitting"**
Papers line: "CEVS • GHCEVS • 2CCEDVS • Bentert et al."
- Splitting defined; theory (FPT, approximation)
- Only hand-made greedy rules in practice
- Never compared with the optimum

Question pill: "Can splitting decisions beat greedy rules?"

**Box 2 (green): "Pure Splitting, Many Targets"**
Papers line: "Firbas & Sorge • Firbas et al. • Nöllenburg et al. • Epasto et al."
- One operation: clustering, planarity, drawing, circuits
- Mostly complexity results
- One method per target

Question pill: "Can one method serve several targets?"

**Box 3 (orange): "Exact Methods & Benchmarks"**
Papers line: "Böcker et al. • Bläsius et al. • PACE 2021 • LFR • FBCubed"
- Exact cluster editing up to about 1,000 vertices
- Public benchmarks and quality metrics
- Nothing built for splitting

Question pill: "How far from optimal are splitting heuristics?"

**Box 4 (purple): "RL for Graph Optimization"**
Papers line: "S2V-DQN • ECO-DQN • Li et al. (TNNLS 2025)"
- Learned construction and improvement search
- Bilevel GNN + dueling DQN beats greedy on multicut
- No overlap: the graph only shrinks

Question pill: "Can RL handle overlap, where vertices are copied?"

**Red box: "RESEARCH GAP"**
"No learned method exists for any vertex-splitting problem, no method is shared across splitting targets, and splitting heuristics have never been measured against the optimum."

**Evidence strip (3 small chips, label "Our preliminary evidence"):**
- "GHCEVS: **+73%** above optimum (150 graphs)"
- "Exact solver fails on dense graphs from **~40 vertices**"
- "Best local search on dense graphs: **4–5%** off after 1 s, 1–2% after 60 s"

**Bottom chevron flow (6 boxes, colours as example):**
"Graph + GHCEVS start" ➜ "GNN scores every vertex" ➜ "Agent picks vertex (+ move type)" ➜ "Local-search move" ➜ "New best? → reward" ➜ "Repeat 2n steps, keep best"

**Tagline (navy, bold):** "RL decides WHERE the search acts ≠ a fixed hand-designed rule"

**Notes:** All four themes converge on one gap. Our own experiments show the room. The published heuristic is far off, exact solvers break on dense graphs, and even good search is slow there, so better choices of where to act matter.

---

## Slide 4: Research Questions and Proposed Contribution
**Layout (as example slide 4):** a main-question banner at the top; left column with "Sub-Questions" (coloured RQ labels plus text) and "Hypotheses" (H labels plus text) in an orange box; right column "Objectives & Proposed Contribution" with an objectives list and a vertical "Contribution Flow" stack plus tagline.

**Title bar:** "Research Questions and Proposed Contribution"

**Main Research Question (banner):**
"Can a reinforcement-learning agent learn where to apply local moves in vertex-splitting problems, so that it beats the same search without learning at equal budgets, with one design for three clustering problems with splitting?"

**Sub-Questions** (label chip + one line each):
- **RQ1 Learning:** On dense CEVS graphs (20–40 vertices), does learned vertex choice beat unguided and random choice at equal steps and equal time?
- **RQ2 Generalisation:** Trained on 20–40 vertices, does it still win on 60–200 vertices, unseen graph types and real PACE graphs?
- **RQ3 Generality:** Does the same agent work for 2-club and split-only clustering by swapping only the problem plug-in?
- **RQ4 Ablation:** Which parts drive the gain: the bilevel graph, features, reward, team size H, or letting the agent also choose the move?

**Hypotheses (orange box):**
- **H1:** The learned policy reaches fewer operations than unguided search, with a significant paired difference.
- **H2:** The advantage persists at 2–5× the training size and on real PACE graphs.
- **H3:** With retraining but no design change, the agent beats 2CCEDVS and its own unguided search on 2-club benchmarks.
- **H4:** Removing same-cluster edges or the ensemble reduces the gain; a learned team of 10 beats best-of-10 baselines at equal time.

**Objectives & Proposed Contribution (right column):**
- **O1** Problem-independent environment: clusters, reversible moves, plug-in costs. ✓ done (M0)
- **O2** Bilevel GNN agent with n-step dueling double DQN; learns on tiny graphs. ✓ done (M1)
- **O3** Beat unguided search on dense CEVS graphs (go/no-go). ◐ partly (M2)
- **O4** Generalisation to larger, unseen and real graphs (M3)
- **O5** Plug-ins for 2-club and split-only (planarization: future work, D62)
- **O6** Ablations, statistics, open code and data

Use small status chips: ✓ green, ◐ orange, empty grey for not started.

**Contributions (3 short lines above the flow):**
- **C1** First learned method for vertex splitting: copies = cluster memberships, so the graph never grows
- **C2** One agent design; each splitting problem is a plug-in
- **C3** Fair evaluation: equal steps and time vs the same search without learning, exact optima, paired statistics

**Contribution Flow (vertical stack of pills, each a different colour):**
START (GHCEVS clusters) → OBSERVE (graph + clusters) → SCORE (bilevel GNN) → CHOOSE (vertex [+ move type]) → MOVE (plug-in applies best move) → REWARD (only on a new best)

**Tagline under the flow:** "Local search stays the engine; RL decides where it acts."

**Notes:** RQ1 is the go/no-go question. The contribution is the RL method; exact solvers and local search are only evaluation tools.

---

## Slide 5: Proposed Methodology and Experimental Evaluation
**Layout (as example slide 5):** top row with "A. Experimental Setup" (two-column table, left) and "B. Proposed Architecture / Learning Loop" (diagram, right); bottom row with three boxes: "C. Variables" (blue), "D. Validation & Metrics" (green, with a formula pill), "E. Comparison & Statistics" (orange).

**Title bar:** "Proposed Methodology and Experimental Evaluation"

**A. Experimental Setup (table):**
| | |
|---|---|
| Problems | CEVS → 2-club → split-only (planarization: future work) |
| Training data | Fresh dense graphs, 20–40 vertices (ER p = 0.3–0.5, planted overlapping groups) |
| Test data | 115 fixed graphs: ER 30% / 50%, planted, dense LFR (unseen), PACE 2021 (real, unseen) |
| Episode | Start from GHCEVS clusters; 2n steps; keep the best |
| Action | Version A: pick vertex · Version B: pick vertex + move type |
| Network | GNN, 2 message-passing rounds, 64-dim, two edge types (original + same-cluster), dueling head |
| Learning | 3-step dueling double DQN, γ = 0.95, ε 0.3 → 0.05 |
| Inference | One policy (H = 1) and a team of 10 snapshots (H = 10) |
| Tools | Python • PyTorch • CUDA • RTX A4500 |
| Seeds | Fixed seeds; final runs with ≥ 5 training seeds |

**B. Proposed Architecture / Learning Loop (draw natively, as the example's loop):**
Chevron row: "Graph + current clusters" ➜ "Bilevel GNN" ➜ "Q-value per vertex" ➜ "Agent picks v (+ move)" ➜ "Plug-in applies move"
Then a decision box: "New best solution?"
- YES (green) → "Reward = improvement; keep solution"
- NO (orange) → "Reward 0; continue (uphill moves allowed)"

Loop arrow back to the start, labelled "repeat for 2n steps". Final box: "Best clusters → legal operation sequence (checked)".
`assets/rl_loop_diagram.png` shows the same loop and can be used as a reference or fallback.

Under the loop, a checkpoint strip of 5 small chips:
"M0 environment ✓" · "M1 tiny graphs ✓" · "M2 dense: team ✓, single = greedy ◐" · "Next: Version B + speed" · "M3 generalisation"

**C. Variables (blue box)**

*Independent*
- Method / policy (learned A or B, greedy, random, local search, GHCEVS, best-of-N)
- Graph family and density
- Graph size n
- Budget: steps and seconds
- Team size H (1 or 10)

*Dependent*
- Number of operations k
- Gap to reference
- Number of splits, runtime, steps
- Clustering quality (FBCubed) where ground truth exists

**D. Validation & Metrics (green box)**
- **Solution quality:** operations k (main metric)
- **Gap:** to the optimum, lower bound or best known
- **Speed:** steps and time to reach a target
- **Structure:** number of splits
- **Clustering quality:** FBCubed (planted, LFR); F-score (2-club)

Formula pill: "Gap = (k − k_ref) / k_ref × 100%"

**E. Comparison & Statistics (orange box)**

*Comparison / controls*
- **Unguided search:** same game, greedy vertex choice (main ablation)
- **Random choice:** same game, random vertex
- **GHCEVS + best-of-N:** published baseline with restarts
- **Iterated local search:** strongest non-learned heuristic
- **Exact ILP:** optimum where solvable
- **2-club:** 2CCEDVS, ClusterONE, MCL

*Statistical analysis*
- Same graphs, equal steps **and** equal time
- Wins / ties / losses; Wilcoxon signed-rank + Holm correction
- 95% bootstrap CI; ≥ 5 training seeds

**Notes:** Everything runs on the same graphs with the same budget. The main comparison is the same search without learning, so any gain is due to learning.

---

## Backup slide (optional, after slide 5): Preliminary Results (Phase 2)
**Layout:** title bar; the chart `assets/preliminary_rl_results.png` across the top two-thirds; three takeaway boxes below (green, blue, orange).

**Title bar:** "Preliminary Results: Does the Agent Learn?"

**Takeaway 1 (green): "M1 passed: it learns"**
- 60 tiny graphs with known optimum
- Learned: **90%** solved optimally in **14.8** steps
- Greedy: 87% in 18.3 steps · Random: 12% in 35.7 steps

**Takeaway 2 (blue): "M2: the team wins, a single player ties"**
- 115 dense test graphs, % above best known
- Team of 10: learned **1.33%** vs greedy 1.76% (p = 0.0003)
- One player: learned 3.29% vs greedy 3.01% (p = 0.68, tie)

**Takeaway 3 (orange): "The gain is learning, not variety"**
- Learned snapshots **0.32%** vs 10 different greedy players 0.64% (p = 0.0009)
- Strongest on ER 50% and dense LFR
- Next: Version B (agent picks the move) and speed (now 3× fewer steps/s)

**Notes:** Honest status: the go/no-go is only partly passed. The ensemble gain is real and comes from learning, but one learned player is not yet better than greedy. Version B targets exactly that.
