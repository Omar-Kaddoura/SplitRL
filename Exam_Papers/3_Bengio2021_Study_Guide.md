# Study Guide: Bengio, Lodi & Prouvost (2021): ML for Combinatorial Optimization

**Citation:** Y. Bengio, A. Lodi, A. Prouvost, "Machine learning for
combinatorial optimization: A methodological tour d'horizon,"
*European Journal of Operational Research*, 290(2):405–421, 2021.
DOI: 10.1016/j.ejor.2020.07.063
**Journal:** EJOR (Q1)
**Note:** The PDF in this folder is the arXiv version (47 pages). The
content is the same as the journal version, but the page numbers differ.

**Type of paper:** a **survey and position paper**. It has no new
algorithm and no experiments. It organizes the field and gives advice.
It's easy to read: almost no math.

---

## 1. The paper in one sentence
Combinatorial optimization (CO) algorithms are full of hand-made
decisions, and machine learning (ML) can make those decisions better if
we **learn on a distribution of similar problem instances**.

---

## 2. The core motivation
- CO problems (TSP, scheduling, MILP, clustering, ...) are **NP-hard**.
- Real solvers still work because experts add **hand-crafted heuristics**
  for decisions that are too expensive to compute exactly.
- **Idea:** let ML learn those decisions from data.

**The Montreal delivery company example (worth remembering):**
A company in Montreal solves TSPs every day. The routes are different
each day but **look similar**: many customers downtown, few on the
mountain, and grid-shaped streets. The company doesn't need an algorithm
for *all* TSPs, only for *its own* TSPs. ML can specialize an algorithm
to that **distribution of instances**.

**Main message of the paper:** treat optimization problems as **data
points**, and ask *which distribution of problems* you are learning on.

---

## 3. View 1: HOW the policy is learned (Section 3.1)

```
 DEMONSTRATION (imitation)            EXPERIENCE (reinforcement learning)
 ┌──────────┐   copy   ┌──────┐       ┌──────┐  action  ┌─────────────┐
 │  Expert  │ ───────▶ │  ML  │       │  ML  │ ───────▶ │ Environment │
 │ (slow but│          │policy│       │policy│ ◀─────── │             │
 │  good)   │          └──────┘       └──────┘  reward  └─────────────┘
 └──────────┘
 Goal: imitate the expert, faster     Goal: maximize total reward
```

| | Demonstration (imitation learning) | Experience (RL) |
|---|---|---|
| Learns from | Expert's decisions (supervised targets) | Reward signal |
| Can beat the expert? | **No**, only roughly match it | **Yes**, potentially |
| Training cost | Lower | Much higher |
| When to use | Expert is good but too slow | No good expert exists |
| Example | Approximating *strong branching* in branch-and-bound (Khalil 2016, Alvarez) | Learning the greedy node choice for TSP with a GNN + Q-learning (**Khalil/Dai et al. 2017**) |

**Advice from the paper:** start with imitation, then refine with RL.
AlphaGo did this.

---

## 4. View 2: WHERE ML sits in the algorithm (Section 3.2), the most likely exam question

```
 (a) END-TO-END
     Problem ──▶ [ ML ] ──▶ Solution

 (b) LEARNING TO CONFIGURE ALGORITHMS
     Problem ──▶ [ ML ] ──▶ settings ──▶ [ OR algorithm ] ──▶ Solution

 (c) ML ALONGSIDE OPTIMIZATION
     Problem ──▶ [ OR algorithm ] ──▶ Solution
                    │      ▲
              state │      │ decision
                    ▼      │
                   [  ML  ]      (called many times during the run)
```

| Type | What ML does | Examples from the paper |
|---|---|---|
| **(a) End-to-end** | ML outputs the solution directly | Pointer networks for TSP (Vinyals 2015), RL for TSP (Bello 2017, Kool 2018), Larsen 2018 |
| **(b) Configure** | ML runs **once**, before the solver, to choose parameters or a method | Whether to use a Dantzig–Wolfe decomposition (Kruber 2017), whether to linearize a quadratic problem (Bonami 2018) |
| **(c) Alongside** | The solver **repeatedly asks** ML for decisions | Choosing the branching variable in branch-and-bound (Gasse 2019), when to run heuristics (Khalil 2017b) |

**Exactness:**
- (a) gives **no** guarantee of optimality and only weak feasibility guarantees.
- (b) and (c) **keep the solver exact**, as long as every choice ML can
  make is a valid one.

---

## 5. The learning objective (Section 4), simplified
- Instances come from an (unknown) **distribution P**.
- We want the algorithm that is best **on average over P**:
  `min over algorithms a of E_{i~P} [ m(i, a) ]`, where m = performance (cost, time, ...)
- We only have samples, so we use **train / validation / test** sets.
  This is ordinary ML practice.
- **Surrogate objectives:** in imitation, the loss is "match the expert",
  not the real goal, so always **report the real performance metric**
  as well as accuracy.
- **Reward shaping:** if the reward only arrives at the end (sparse),
  add intermediate rewards. These can introduce unwanted behaviour, so
  design them with care.

### Generalization (Section 4.3)
- "Learning without generalization is pointless!"
- Two axes of a distribution: **structure** (what kind of problem) and **size**.
- Policies trained on small instances often **get worse on bigger ones**.
- Learning that is too general (all MILPs) is hard. Learning that is
  too narrow can't be reused. **Recommendation: a distribution small
  enough to exploit its structure.**

**Single-instance learning:** learning while solving one instance. It
only makes sense in setting (c).

---

## 6. Challenges (Section 6), easy to memorize as FMSD
| Challenge | Meaning |
|---|---|
| **F**easibility | ML outputs may break constraints, and neural networks find hard constraints difficult to respect |
| **M**odelling | Which architecture? Graphs → **GNNs** are the natural choice |
| **S**caling | Models trained on small graphs degrade on large ones (seen in all TSP papers) |
| **D**ata generation | Where do training instances come from? Generating realistic ones is hard |

Also discussed: **partial observability** (the full solver state is too
big to use, so it has to be summarized).

---

## 7. Conclusions of the paper
1. Imitation is worth it only if it's **much faster** than the expert.
2. RL can **beat** current policies, given enough training.
3. Learn on a **focused distribution** to exploit its structure.
4. **Combining** ML with classical CO algorithms beats pure end-to-end ML,
   because it keeps the guarantees.

---

## 8. How this connects to YOUR work and your other two papers

**Where your work fits in the framework:**
- **How it learns:** **Experience (RL)**. No expert gives the optimal
  split decisions, so the agent learns from reward.
- **Where ML sits:** inside the search, the agent makes repeated
  decisions (where to split or resolve a conflict). That is closest to
  **(c) ML alongside optimization**. Your direct game is also close to
  **(a) end-to-end with a constructive heuristic** (like Khalil/Dai 2017),
  but each step is still a valid operation, so **every solution is feasible**.
- **Distribution:** you train on generated graph families of specific
  sizes, which is the paper's "focused distribution" advice.
- **Challenges you face:** scaling (small graphs → bigger graphs),
  data generation, modelling (a GNN).

**Story that connects all three exam papers:**
```
  Fellows 2011  ──▶  THE PROBLEM:   overlapping clustering is NP-hard
  Bengio 2021   ──▶  THE FRAMEWORK: why and how ML/RL helps with hard CO
  Li 2025       ──▶  THE METHOD:    a concrete RL + GNN example (multicut)
  Your work     ──▶  apply that method to overlapping clustering via splitting
```

---

## 9. Likely exam questions and short answers

**Q: What are the two motivations for using ML in CO?**
(1) Approximate a good but slow expert decision quickly. (2) Discover
better decisions where expert knowledge is lacking.

**Q: Imitation vs. RL: differences, pros and cons?**
Imitation copies an expert: it's cheaper but can't beat the expert, and
errors accumulate. RL learns from reward: it can beat experts, but it's
expensive and needs a reward design and enough exploration.

**Q: The three ways to combine ML and CO? Give an example of each.**
End-to-end (pointer networks for TSP), configuring algorithms (deciding
whether to linearize a problem), alongside (learned branching in B&B).

**Q: Which type keeps exactness?**
(b) and (c), as long as every choice ML can make is valid. (a) gives no guarantees.

**Q: Why does the instance distribution matter?**
ML only helps if instances share structure. Performance is measured as
an expectation over that distribution, and generalization is relative to it.

**Q: What are the main challenges?**
Feasibility, modelling, scaling, data generation.

**Q: Where would you place Li et al. 2025 in this framework?**
Learned by experience (DQN). Each step is an edge contraction chosen by
ML, building the solution step by step, so it's a constructive heuristic
in the style of Khalil/Dai 2017. Every step stays feasible.

**Q: Weaknesses of the paper?**
It's a 2018–2020 survey, so it predates newer work (for example
transformers and LLMs for CO). It has no experiments, and it focuses
mostly on MILP and branch-and-bound.

---

## 10. Key terms cheat sheet
- **Combinatorial optimization (CO):** choosing the best option from a finite but huge set (TSP, scheduling, clustering).
- **MILP:** mixed-integer linear programming.
- **Branch-and-bound (B&B):** an exact method that splits the problem into subproblems and prunes using bounds.
- **Strong branching:** a very good but slow rule for choosing the variable to branch on.
- **Policy:** a function from state to action.
- **Return:** the sum of (discounted) future rewards.
- **GNN:** a graph neural network, which processes graphs of any size by message passing.
- **Hyper-heuristic:** a heuristic that chooses among other heuristics.
