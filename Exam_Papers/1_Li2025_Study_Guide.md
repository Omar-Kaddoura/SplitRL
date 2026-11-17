# Study Guide: Li et al. (2025): Deep Graph RL for the Multicut Problem

**Citation:** Z. Li, X. Yang, Y. Zhang, S. Zeng, J. Yuan, J. Liu, Z. Liu, H. Han,
"Deep Graph Reinforcement Learning for Solving Multicut Problem,"
*IEEE Transactions on Neural Networks and Learning Systems*, vol. 36, no. 7,
pp. 12707–12720, July 2025. DOI: 10.1109/TNNLS.2024.3443413
**Journal:** IEEE TNNLS (Q1)
**Code:** https://github.com/lizhenchen/DGRL_solve_multicut

---

## 1. The paper in one sentence
The authors train an RL agent that solves the multicut (correlation
clustering) problem by **merging edges one at a time**, and it beats
the existing hand-designed heuristics.

---

## 2. The problem: Minimum Cost Multicut (MCMP)
- **Input:** a graph where every edge has a cost `w_e`, which can be positive or negative.
  - Positive cost: the two endpoints *should stay together*, so cutting the edge costs you.
  - Negative cost: the two endpoints *should be separated*, so cutting the edge pays you.
- **Goal:** split the nodes into clusters. A **cut** edge is one whose
  endpoints end up in different clusters. Minimize the total cost of the
  cut edges.
- The **number of clusters is not given**. The solution decides it.
- **Multicut = correlation clustering.** They are the same problem family.
- **NP-hard.** As an integer program it needs **cycle constraints**: no
  cycle may contain exactly one cut edge. Otherwise the clusters would be
  inconsistent.

```
  Example                     Solution
  A ——(+3)—— B                [A B]   [C]
   \        /                   cut edges: B–C, A–C
  (−2)   (−1)                   cost = (−1) + (−2) = −3   (good, very negative)
     \    /
       C
```

---

## 3. The problem with existing methods (their motivation)
1. **They don't learn.** Every instance is solved from scratch, even
   when instances from the same application look alike.
2. **They are greedy and short-sighted.** Example: **GAEC** (Greedy
   Additive Edge Contraction) always merges the edge with the *largest
   cost right now*. It never asks whether that choice will hurt later.

**Their idea:** RL optimizes *long-term* reward, so it can make a move
that looks worse now but leads to a better final answer.

---

## 4. Their method in three parts

### Part A: The game (EC-MDP = Edge Contraction Markov Decision Process)

```
 start: every node is its own cluster (every edge is cut)
   │
   ▼
 ┌─────────────────────────────────────────────┐
 │ STATE  = current contracted graph           │
 │          + original graph with cut marks    │
 │ ACTION = pick one edge and CONTRACT it      │
 │          (merge its two endpoints)          │
 │ REWARD = how much the objective improved    │
 │          (= the weight of the merged edge)  │
 └─────────────────────────────────────────────┘
   │  repeat
   ▼
 STOP when no edge with positive weight is left
```

| MDP element | In this paper |
|---|---|
| State | Contracted graph + original graph with cut marks |
| Action | Contract one edge |
| Transition | Deterministic: merge 2 nodes, sum parallel edge weights |
| Reward | Objective improvement = weight of the contracted edge |
| Discount γ | 0.95 (balances short-term and long-term) |
| Termination | No positive-weight edge remains |

**Key point:** every state is a valid clustering, so the agent can
**never produce an infeasible solution**. That is why no repair step
(post-processing) is needed.

**Why γ matters:** with a low γ the agent only cares about the next
reward, so it behaves like GAEC. With a high γ it plans further ahead.

### Part B: The neural network (SS2V = Subgraph Structure2Vec)
- A **graph neural network (GNN)** based on Structure2Vec (from Dai et al. 2017).
- **"Bilevel":** it reads **two graphs at once**:
  1. the **contracted graph** (big picture: how the clusters connect)
  2. the **original graph** with cut marks (detail: what is inside each cluster)
- **2 rounds** of message passing and **64-dimensional** embeddings.
- It outputs a **Q-value for every edge**: "how good is merging this edge?"

### Part C: The RL algorithm (N-step D3QN)
D3QN = **D**ueling **D**ouble **D**eep **Q**-**N**etwork:
- **Deep Q-Network:** learns Q(state, action) with a neural network.
- **Double:** uses a second "target" network to avoid overestimating Q-values.
- **Dueling:** splits Q into *state value* + *advantage of each action*.
- **N-step (N = 3):** uses rewards from 3 steps ahead, so it learns faster.
- **Experience replay:** stores past moves and trains on random batches.
- **Exploration:** ε-greedy, with ε going from 0.3 down to 0.05.

### Bonus: ensemble inference at test time
They keep **H = 10** of the best saved policies, run all of them on each
test graph, and **keep the best answer**. Most of the gain comes from
going from H = 1 to H ≈ 3.

---

## 5. Experiments

| Item | Setting |
|---|---|
| Synthetic graphs | Barabási–Albert (BA), Watts–Strogatz (WS), Erdős–Rényi (ER) |
| Sizes | 20, 40, 60 nodes (training); 80, 100, 120 (generalization test) |
| Edge weights | Uniform in [−1, 1] |
| Data split | 500 train / 50 validation / 50 test |
| Real data | OpenGM2 benchmark: image segmentation, 3-D electron microscopy, social networks (karate, lesmis, football), cropped to 25–50 nodes |
| Baselines | ~10 heuristics: BEST, FIRST, VOTE, PIVOT, GAEC, GF, BEC, CGC, FM, KLj |
| Gold standard | CPLEX (exact solver) |

### Main results
1. **With H = 10:** better than **all** the non-exact solvers on every dataset.
2. **With H = 1:** better than the greedy (monotone) solvers in most
   cases, but not always better than local search (KLj, FM).
3. **Speed:** under 0.5 s per instance with up to 60 nodes. It's slower
   than simple greedy methods, but runs in polynomial time,
   **O(|V|·|E|)**.
4. **Generalization:** it works fairly well on bigger graphs from the same
   model (especially BA), and worse on ER graphs.
5. **Ablation:** using **both** graphs beats using only one, and **2**
   message-passing rounds is the best setting.

---

## 6. Contributions (as the authors state them)
1. The first RL method that solves multicut **end-to-end** with **no
   post-processing**.
2. A new GNN, **SS2V**, for graphs that **change size** (they shrink as
   edges merge).
3. Strong experimental results on synthetic and real data.

---

## 7. Limitations and future work (from Section VII)
- Only **small graphs** (≤ 60 nodes for training).
- Actions are **irreversible**: once two nodes are merged they can't be separated.
- Their future work: better RL algorithms, using dual information,
  **reversible moves**, divide-and-conquer for big graphs, **other
  graph-partitioning problems**, directed graphs.

---

## 8. How this connects to YOUR work
| Li et al. | Your work |
|---|---|
| Multicut / correlation clustering | Cluster Editing **with Vertex Splitting** (CEVS) |
| Clusters **cannot overlap** | Clusters **can overlap** (a split vertex joins two clusters) |
| Action = merge an edge | Action = choose where to split / resolve a conflict |
| Graph **shrinks** | Graph **grows** (splitting creates copies) |
| Beats greedy GAEC | You want to beat the greedy GHCEVS |

**What to say:** "Li et al. showed RL can beat greedy heuristics for
non-overlapping clustering. Their own future work lists extending to
other partitioning problems. I extend the idea to **overlapping**
clustering through vertex splitting."

---

## 9. Likely exam questions and short answers

**Q: What is the multicut problem?**
Partition a graph to minimize the total cost of the cut edges. The number
of clusters is not fixed. It's NP-hard.

**Q: Why use RL instead of a greedy heuristic?**
Greedy methods are short-sighted. RL maximizes the *total future reward*,
so it can accept a worse move now for a better final result. It also
learns patterns shared by similar instances.

**Q: Define the MDP (state, action, reward).**
State = contracted graph + original graph. Action = contract one edge.
Reward = improvement in the objective. It stops when no positive-weight edge is left.

**Q: Why are solutions always feasible?**
Every contraction gives a valid partition, so the cycle constraints are never violated.

**Q: What does "bilevel" mean in SS2V?**
It extracts features from two levels: the contracted graph (between
clusters) and the original graph (inside clusters).

**Q: What is D3QN? Explain each "D".**
Dueling (value + advantage), Double (target network prevents
overestimation), Deep Q-Network. N-step means 3-step returns.

**Q: What is ensemble inference?**
Run 10 trained policies on the same graph and keep the best answer.

**Q: Weaknesses?**
Small graphs only, irreversible moves, slower than simple greedy
methods, weaker generalization on random (ER) graphs, and H = 10 means
10 times the work at test time.

---

## 10. Key terms cheat sheet
- **Edge contraction:** merge two endpoints into one node and sum the weights of parallel edges.
- **GAEC:** greedy baseline that always contracts the highest-weight edge.
- **KLj (Kernighan–Lin with joins):** local search that can move nodes between clusters.
- **CPLEX:** commercial exact solver, used as the "gold standard".
- **Q-value:** expected total future reward of taking an action in a state.
- **ε-greedy:** with probability ε pick a random action (explore), otherwise pick the best one (exploit).
- **Out-of-distribution generalization:** testing on graphs that differ from the training graphs.
