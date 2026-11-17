# Study Guide: Fellows et al. (2011): Graph-Based Data Clustering with Overlaps

**Citation:** M. R. Fellows, J. Guo, C. Komusiewicz, R. Niedermeier,
J. Uhlmann, "Graph-based data clustering with overlaps,"
*Discrete Optimization*, 8(1):2–17, 2011. DOI: 10.1016/j.disopt.2010.09.006
**Journal:** Discrete Optimization (Q2, not Q1)
**Note:** The PDF in this folder is the authors' accepted version (32 pages).
A short conference version appeared at COCOON 2009.

**Type of paper:** pure **theory**: definitions, theorems and proofs.
**There are no experiments.** Don't memorize the proofs. Learn the
definitions, the results table and the main ideas.

---

## 1. The paper in one sentence
Cluster Editing forces clusters to be disjoint. This paper defines new
versions where **clusters may overlap** up to a limit **s**, and works
out how computationally hard each version is.

---

## 2. Background: Cluster Editing
- **Input:** a graph G and a number k.
- **Question:** can you add or delete **at most k edges** so that the
  graph becomes a **cluster graph** (a disjoint union of cliques)?
- It's NP-hard and has been studied a lot.

```
 Before                     After (1 edge deleted)
 a — b — c                  a — b     c
 |  /                       |  /
 d                          d
 (b–c makes it messy)       two cliques: {a,b,d} and {c}
```

**The problem:** real data has **overlapping** groups. A protein can
belong to two complexes, and a person can belong to two communities.
Cluster Editing can't express that.

---

## 3. The new idea: allow overlap, but limit it with s
A **cluster** here = a **maximal clique** (a clique you can't extend).

| Definition | Meaning |
|---|---|
| **s-vertex-overlap** | Every **vertex** is in **at most s** maximal cliques |
| **s-edge-overlap** | Every **edge** is in **at most s** maximal cliques |

- **s = 1, vertex version:** each vertex is in one clique, which is exactly ordinary **Cluster Editing**.
- So these problems **generalize** Cluster Editing.

```
 2-vertex-overlap example:
   {a, b, c}  and  {c, d, e}   share vertex c
   c is in 2 maximal cliques → allowed when s = 2
```

Each property gives **3 problems**:
- **Editing:** add or delete edges
- **Deletion:** only delete edges
- **Addition:** only add edges

That's 2 properties × 3 operations = **6 problems**.

---

## 4. The four main results

### Result 1: Checking is easy (Theorem 1)
Given a graph, you can check in **polynomial time** whether it already has
the s-overlap property.
**How:** for each vertex, list the maximal cliques in its neighbourhood.
If you find s+1 of them, stop: the property is violated.

### Result 2: Forbidden subgraphs
For any fixed s, each property can be described by a **finite list of
small forbidden induced subgraphs**. The property holds exactly when none
of them appears.
**Remember this one:** **1-edge-overlap graphs = diamond-free graphs**,
where a diamond is K₄ minus one edge.

```
  Diamond:     a
              / \
             b — c      edge b–c is in TWO maximal cliques
              \ /       ({a,b,c} and {b,c,d}) → violates 1-edge-overlap
               d
```

### Result 3: Complexity dichotomy (Table 1), the most important result

|              | s-vertex-overlap               | s-edge-overlap                 |
|--------------|--------------------------------|--------------------------------|
| **Editing**  | NP-hard for all s ≥ 1          | NP-hard for all s ≥ 1          |
| **Deletion** | NP-hard for all s ≥ 1          | NP-hard for all s ≥ 1          |
| **Addition** | **P for s = 1**, NP-hard s ≥ 2 | **P for s = 1**, NP-hard s ≥ 2 |

- Almost everything is **NP-hard**.
- The only easy cases are **addition-only with s = 1**: just turn every
  connected component into a clique.
- Surprise: addition is easy for s = 1 but becomes **NP-hard as soon as s = 2**.

**Key proof trick (Lemma 2): hardness carries upward.** If a problem is
NP-hard for s, it's NP-hard for s + 1. To use up one "overlap slot",
attach a **big new clique** to every vertex. The new instance with s + 1
behaves like the old one with s.

### Result 4: Parameterized complexity (k = number of edits)
| Parameter | Result |
|---|---|
| **k alone** (s unbounded) | **W[1]-hard**: probably not fixed-parameter tractable |
| **s and k together** | **Fixed-parameter tractable (FPT)**, using the finite forbidden-subgraph lists |

**Kernels** (shrink the graph in polynomial time to a size that depends only on k):
- 1-edge-overlap **deletion**: kernel with **O(k⁴)** vertices
- 2-vertex-overlap **deletion**: kernel with **O(k³)** vertices

---

## 5. Concepts you must be able to explain

**NP-hard:** no polynomial-time algorithm is believed to exist.

**Fixed-parameter tractable (FPT):** solvable in time `f(k) · n^O(1)`.
The exponential part depends only on k, so the problem is fast when k is small.

**W[1]-hard:** the parameterized version of "NP-hard". Such a problem is
believed **not** to be FPT.

**Kernelization / problem kernel:** polynomial-time preprocessing
(data-reduction rules) that shrinks the instance to size f(k) without
changing the answer.

**Maximal clique:** a clique that can't be extended by adding another vertex.

**Induced subgraph:** take some vertices together with *all* the edges between them.

**Forbidden subgraph characterization:** "the graph has property P if
and only if it contains none of these small graphs."

---

## 6. Open problems the authors list (Section 7)
1. Refine the forbidden subgraph characterizations.
2. Faster FPT algorithms and more kernels.
3. **Experimental studies.** None were done in this paper.
4. Approximation algorithms.
5. Overlaps for **correlation clustering**, and denser cluster models than cliques.

---

## 7. How this connects to YOUR work
Both this paper and your work answer the same question: *how do we allow
overlapping clusters in Cluster Editing?* They use **different tools**:

| Fellows et al. 2011 | Your work (CEVS) |
|---|---|
| Overlap by changing **which graphs count** as clusterings | Overlap by a new **operation: vertex splitting** |
| Each vertex in ≤ s maximal cliques | A split vertex becomes copies, each in a different cluster |
| Only edge edits | Edge edits **+ splits** |
| Theory only (complexity) | Algorithms + experiments (RL) |

**What to say:** "Fellows et al. introduced overlapping cluster editing
and showed that almost all versions are NP-hard. That hardness is why
heuristics are needed. Vertex splitting is another model of overlap, and
I use RL to make the splitting decisions. They also called for
experimental studies, which is what my work does."

---

## 8. Likely exam questions and short answers

**Q: What is the difference between s-vertex-overlap and s-edge-overlap?**
Vertex: each vertex is in ≤ s maximal cliques. Edge: each edge is in ≤ s maximal cliques.

**Q: What happens when s = 1?**
1-vertex-overlap = ordinary Cluster Editing (disjoint cliques).
1-edge-overlap = diamond-free graphs.

**Q: Which problems are polynomial-time solvable?**
Only addition with s = 1. Complete each connected component into a clique.

**Q: Why does NP-hardness for s imply NP-hardness for s + 1?**
Attach a large clique to each vertex. This uses one overlap slot, so the
s + 1 problem behaves like the s problem.

**Q: What is a kernel? Give a result from the paper.**
Preprocessing that shrinks the instance to size f(k). Example:
1-edge-overlap deletion has an O(k⁴)-vertex kernel.

**Q: FPT vs W[1]-hard here?**
With k alone (s unbounded): W[1]-hard. With s and k together: FPT.

**Q: Why is this paper relevant if it has no experiments?**
It defines the overlapping-clustering problem family, proves that these
problems are hard (which justifies heuristics and learning), and asks
for experimental work.

**Q: Weaknesses?**
No experiments. Clusters must be exact cliques. The FPT running times
are large. Approximation isn't studied.
