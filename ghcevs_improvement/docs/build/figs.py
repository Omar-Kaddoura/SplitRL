import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "fig")
S = json.load(open(os.path.join(HERE, "summary.json")))

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#4a3aa7", "#e34948"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220,
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 1: split
def fig_split():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2))
    def draw(ax, pos, edges, labels, colors, title, groups=()):
        for (cx, cy, w, h, col) in groups:
            ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.05,rounding_size=0.35",
                                        fc=col, ec="none", alpha=0.16, zorder=0))
        for a, b, style in edges:
            (x1, y1), (x2, y2) = pos[a], pos[b]
            ax.plot([x1, x2], [y1, y2], color=INK2 if style == "-" else RED, lw=1.6,
                    ls="-" if style == "-" else (0, (3, 3)), zorder=1)
        for k, (x, y) in pos.items():
            ax.add_patch(Circle((x, y), 0.22, fc=colors.get(k, "white"), ec=INK, lw=1.3, zorder=2))
            ax.text(x, y, labels.get(k, k), ha="center", va="center", fontsize=10, zorder=3,
                    color="white" if k in colors else INK, fontweight="bold" if k in colors else "normal")
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        ax.set_xlim(-0.6, 4.6); ax.set_ylim(-0.7, 2.3); ax.set_aspect("equal"); ax.axis("off")

    pos = {"a": (0, 2), "u": (0, 0), "v": (2, 1), "w": (4, 0), "b": (4, 2)}
    e = [("a", "u", "-"), ("a", "v", "-"), ("u", "v", "-"), ("v", "w", "-"), ("v", "b", "-"), ("w", "b", "-"),
         ("u", "w", "x")]
    draw(axes[0], pos, e, {}, {"v": ORANGE},
         "(a) Input: v belongs to two groups",
         groups=[(0.7, 1.0, 2.1, 2.7, BLUE), (3.3, 1.0, 2.1, 2.7, AQUA)])
    axes[0].text(2, -0.45, "conflict triple (u, v, w): uv, vw present, uw missing", ha="center", fontsize=8.5, color=RED)

    pos2 = {"a": (0, 2), "u": (0, 0), "v1": (1.35, 1), "v2": (2.65, 1), "w": (4, 0), "b": (4, 2)}
    e2 = [("a", "u", "-"), ("a", "v1", "-"), ("u", "v1", "-"), ("v2", "w", "-"), ("v2", "b", "-"), ("w", "b", "-")]
    draw(axes[1], pos2, e2, {"v1": "v₁", "v2": "v₂"}, {"v1": ORANGE, "v2": ORANGE},
         "(b) After one split: two disjoint cliques",
         groups=[(0.55, 1.0, 1.9, 2.7, BLUE), (3.45, 1.0, 1.9, 2.7, AQUA)])
    axes[1].text(2, -0.45, "cost k = 1 (one split); without splitting k = 2", ha="center", fontsize=8.5, color=INK2)
    save(fig, "fig1_split.png")


# ---------------------------------------------------------------- Fig 2: literature map
def box(ax, x, y, w, h, fc, ec, lw=1.2, alpha=1.0, r=0.02):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.006,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, alpha=alpha, transform=ax.transAxes))


def fig_litmap():
    fig = plt.figure(figsize=(9.2, 7.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    themes = [
        (0.02, 0.62, BLUE, "Theme 1 · Editing + splitting for clustering (13)",
         ["Fellows et al. 2011 – first overlap model", "Abu-Khzam et al. 2018 ★ – defines CEVS (FPT)",
          "Bentert et al. 2024 – 7-approx. (permissive)", "GHCEVS, Abu-Khzam et al. 2021 ★ – greedy",
          "2CCEDVS, Abu-Khzam et al. 2024 ★ – 2-club"],
         "Only hand-made heuristics; never\nscored against the optimum"),
        (0.52, 0.62, AQUA, "Theme 2 · Pure splitting, many targets (12)",
         ["Faria et al. 1998/2001 – splitting number", "Firbas & Sorge 2024 ★ – any hereditary class",
          "Firbas et al. 2024 – split-only clustering", "Nöllenburg et al. 2022 ★ – planarization",
          "Epasto et al. 2017 – ego-splitting"],
         "Same operation, many uses;\nall theory or one-target rules"),
        (0.02, 0.03, YELLOW, "Theme 3 · Exact methods, benchmarks, bounds (8)",
         ["Böcker et al. 2011; Bläsius et al. 2022 – exact CE", "PACE 2021 – public CE benchmark",
          "Veldt 2021 – practical lower bounds", "LFR 2008/2009 – overlapping benchmark",
          "Amigó et al. 2009 – FBCubed"],
         "Tools to judge quality — none\nyet built for splitting"),
        (0.52, 0.03, VIOLET, "Theme 4 · RL for graph optimisation (6)",
         ["Dai et al. 2017 – S2V-DQN (construct)", "Barrett et al. 2020 ★ – ECO-DQN (improve)",
          "Li et al. 2025 ★ – multicut, bilevel GNN, D3QN", "Bengio et al. 2021 – survey",
          "Angelini & Ricci-T. 2023 – fair baselines"],
         "RL works for partitioning;\nnever applied to splitting"),
    ]
    W, H = 0.46, 0.35
    for (x, y, col, title, items, msg) in themes:
        box(ax, x, y, W, H, "white", col, lw=1.6)
        box(ax, x, y + H - 0.055, W, 0.055, col, col, alpha=0.18, r=0.01)
        ax.text(x + 0.015, y + H - 0.028, title, fontsize=9.6, fontweight="bold", va="center", color=INK)
        for i, it in enumerate(items):
            ax.text(x + 0.02, y + H - 0.09 - i * 0.04, "• " + it, fontsize=8.4, color=INK, va="center")
        ax.text(x + 0.02, y + 0.045, "→ " + msg, fontsize=8.4, color=INK2, va="center", style="italic")
    # centre
    cx, cy, cw, ch = 0.25, 0.425, 0.50, 0.15
    box(ax, cx, cy, cw, ch, "#fff6ea", ORANGE, lw=2.0)
    ax.text(0.5, cy + ch - 0.03, "RESEARCH GAP", ha="center", fontsize=10, fontweight="bold", color=ORANGE)
    ax.text(0.5, cy + 0.055,
            "No learned method for any vertex-splitting\nproblem, and no method shared across\nsplitting targets (clustering, 2-club, planarity …)",
            ha="center", va="center", fontsize=8.8, color=INK)
    for (x0, y0, y1) in [(0.25, 0.615, cy + ch), (0.75, 0.615, cy + ch), (0.25, 0.385, cy), (0.75, 0.385, cy)]:
        ax.add_patch(FancyArrowPatch((x0, y0), (x0, y1), transform=ax.transAxes,
                                     arrowstyle="-|>", mutation_scale=12, color=MUTED, lw=1.4))
    ax.text(0.98, -0.005, "★ core reference of this project · (n) = papers in theme · full list in Appendix A",
            ha="right", fontsize=7.8, color=MUTED)
    save(fig, "fig2_litmap.png")


# ---------------------------------------------------------------- Fig 3: headroom (greedy)
def fig_greedy():
    fams = [("planted", "Planted"), ("ws", "WS"), ("lfr", "LFR"), ("ba", "BA"), ("er", "ER")]
    small = S["small"]
    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    series = [(0, "GHCEVS [1]", ORANGE), (2, "Best-of-50 GHCEVS", YELLOW), (4, "Local search, 5 s", BLUE)]
    bw = 0.25
    for j, (idx, lab, col) in enumerate(series):
        xs = [i + (j - 1) * (bw + 0.02) for i in range(len(fams))]
        vals = [small[f][idx] for f, _ in fams]
        ax.bar(xs, vals, bw, color=col, label=lab, zorder=2)
        for x, v in zip(xs, vals):
            ax.text(x, v + 2.5, f"{v:.0f}" if v >= 1 else f"{v:.1f}", ha="center", fontsize=7.6, color=INK2)
    ax.set_xticks(range(len(fams))); ax.set_xticklabels([n for _, n in fams])
    ax.set_ylabel("mean gap to optimum (%)")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.legend(frameon=False, fontsize=8.6, loc="upper right")
    ax.set_title("Sparse graphs, 20–60 vertices, optimum known (150 graphs)", fontsize=10, loc="left", color=INK)
    save(fig, "fig3_greedy.png")


# ---------------------------------------------------------------- Fig 4: headroom (dense, time)
def fig_dense():
    d = S["dense"]
    fams = [("er50", "ER, p = 0.5", ORANGE), ("er30", "ER, p = 0.3", BLUE), ("lfr_dense", "Dense LFR", AQUA),
            ("pace", "PACE 2021 (real)", VIOLET)]
    t = [1, 10, 60]
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    for key, lab, col in fams:
        ys = d[key][1:4]
        ax.plot(t, ys, color=col, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=lab, zorder=3)
        nudge = {"lfr_dense": 0.15, "pace": -0.15}.get(key, 0)
        ax.text(68, ys[-1] + nudge, lab, va="center", fontsize=8.4, color=INK2)
    ax.set_xscale("log"); ax.set_xticks(t); ax.set_xticklabels(["1 s", "10 s", "60 s"]); ax.set_xlim(0.8, 260)
    ax.set_ylabel("mean gap to best-known (%)"); ax.set_xlabel("local-search time budget")
    ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_ylim(0, 5.5)
    ax.set_title("Dense graphs (15–71 % density): where search is still slow", fontsize=10, loc="left", color=INK)
    save(fig, "fig4_dense.png")


# ---------------------------------------------------------------- Fig 5: method
def fig_method():
    fig = plt.figure(figsize=(9.2, 4.2)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    def node(x, y, w, h, title, body, col):
        box(ax, x, y, w, h, "white", col, lw=1.6)
        box(ax, x, y + h - 0.11, w, 0.11, col, col, alpha=0.18, r=0.01)
        ax.text(x + w / 2, y + h - 0.055, title, ha="center", va="center", fontsize=9.4, fontweight="bold")
        ax.text(x + w / 2, y + (h - 0.11) / 2, body, ha="center", va="center", fontsize=8.2, color=INK, linespacing=1.4)
    def arrow(p, q, text=None, off=(0, 0.03)):
        ax.add_patch(FancyArrowPatch(p, q, transform=ax.transAxes, arrowstyle="-|>", mutation_scale=13, color=INK2, lw=1.3,
                                     connectionstyle="arc3,rad=0"))
        if text:
            ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, ha="center", fontsize=7.8, color=INK2)
    node(0.01, 0.52, 0.21, 0.44, "1 · State $s_t$", "graph G (original edges)\n+ current cluster family\n(same-cluster links)\n+ 8 features per vertex\n+ 3 global features", BLUE)
    node(0.27, 0.52, 0.21, 0.44, "2 · Bilevel GNN", "2 message-passing rounds\nover both edge types\n64-dim embeddings\ndueling head:\nQ(s, v) for every vertex", VIOLET)
    node(0.53, 0.52, 0.21, 0.44, "3 · Agent picks v", "$a_t$ = argmax Q(s, v)\n(ε-greedy in training)\nvertices with no\nlegal move are masked", ORANGE)
    node(0.79, 0.52, 0.20, 0.44, "4 · Plug-in moves v", "best move for v:\nsplit / move / remove /\nmerge / pair\n(may be uphill →\nescapes local optima)", AQUA)
    node(0.40, 0.03, 0.34, 0.33, "5 · Reward $r_t$", "(best cost so far − new cost) / n  if new best,\nelse 0  →  Σ $r_t$ = (start − best) / n\nepisode: T = 2n steps, start from GHCEVS", YELLOW)
    arrow((0.225, 0.74), (0.265, 0.74))
    arrow((0.485, 0.74), (0.525, 0.74))
    arrow((0.745, 0.74), (0.785, 0.74))
    arrow((0.89, 0.515), (0.745, 0.25), "new family")
    arrow((0.395, 0.20), (0.11, 0.515), "$s_{t+1}$", off=(-0.03, 0.0))
    ax.text(0.89, 0.18, "Problem plug-in\n(CEVS, 2-club,\nsplit-only, …)\ngives move costs\nand legal moves", ha="center", fontsize=8, color=MUTED, style="italic")
    save(fig, "fig5_method.png")


# ---------------------------------------------------------------- Fig 6: experiment flow
def fig_flow():
    fig = plt.figure(figsize=(9.2, 2.9)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    steps = [("M0", "Environment\ncorrect", "done", AQUA), ("M1", "Learns on tiny\ngraphs (opt. known)", "code ready", BLUE),
             ("M2", "Dense 20–40 nodes:\nbeats unguided\nsearch?", "go / no-go", ORANGE),
             ("M3", "Generalises:\n60–100 nodes,\nPACE, new types", "", BLUE),
             ("P3", "Plug-ins:\n2-club, split-only,\nplanarization", "", VIOLET),
             ("P4", "Full evaluation\n+ paper", "", YELLOW)]
    w, gap = 0.14, 0.03
    for i, (tag, txt, note, col) in enumerate(steps):
        x = 0.01 + i * (w + gap)
        box(ax, x, 0.30, w, 0.52, "white", col, lw=1.8 if tag == "M2" else 1.3)
        box(ax, x, 0.70, w, 0.12, col, col, alpha=0.2, r=0.01)
        ax.text(x + w / 2, 0.76, tag, ha="center", va="center", fontweight="bold", fontsize=10)
        ax.text(x + w / 2, 0.50, txt, ha="center", va="center", fontsize=8.3, linespacing=1.35)
        if note:
            ax.text(x + w / 2, 0.22, note, ha="center", fontsize=8.2, color=ORANGE if tag == "M2" else INK2,
                    fontweight="bold" if tag == "M2" else "normal")
        if i:
            ax.add_patch(FancyArrowPatch((x - gap + 0.001, 0.56), (x - 0.001, 0.56), transform=ax.transAxes,
                                         arrowstyle="-|>", mutation_scale=11, color=INK2))
    x2 = 0.01 + 2 * (w + gap)
    ax.add_patch(FancyArrowPatch((x2 + w / 2, 0.18), (x2 + w / 2, 0.04), transform=ax.transAxes,
                                 arrowstyle="-|>", mutation_scale=11, color=ORANGE))
    ax.text(x2 + w / 2 + 0.01, 0.03, "no-go → revise design (features, Version B, reward) before going on",
            fontsize=8.2, color=ORANGE, va="center")
    save(fig, "fig6_flow.png")


# ---------------------------------------------------------------- Fig 7: Gantt
def fig_gantt():
    months = ["Oct\n2026", "Nov", "Dec", "Jan\n2027", "Feb", "Mar", "Apr", "May", "Jun"]
    tasks = [
        ("WP1 Literature & novelty check", 0, 1.5, INK2),
        ("WP2 RL core: M1 tiny graphs", 0, 0.6, BLUE),
        ("WP2 M2 dense go/no-go", 0.5, 2.0, ORANGE),
        ("WP2 M3 generalisation (+ Version B)", 2.0, 3.5, BLUE),
        ("WP3 2-club plug-in vs 2CCEDVS", 3.3, 4.6, VIOLET),
        ("WP3 split-only plug-in", 4.2, 5.3, VIOLET),
        ("WP3 planarization (feasibility first)", 4.8, 6.0, VIOLET),
        ("WP4 Final runs, ablations, statistics", 5.5, 7.2, AQUA),
        ("WP5 Writing & submission", 6.5, 9.0, YELLOW),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    for i, (name, s, e, col) in enumerate(tasks):
        ax.barh(i, e - s, left=s, height=0.55, color=col, zorder=2)
    ax.set_yticks(range(len(tasks))); ax.set_yticklabels([t[0] for t in tasks], fontsize=8.6)
    ax.invert_yaxis()
    ax.set_xticks([m + 0.5 for m in range(9)]); ax.set_xticklabels(months, fontsize=8.4)
    ax.set_xlim(0, 9); ax.xaxis.grid(False)
    for m in range(10): ax.axvline(m, color=GRID, lw=0.8, zorder=0)
    for x, lab in [(2.0, "M2 decision"), (7.2, "results frozen"), (9.0, "submit")]:
        ax.axvline(x, color=ORANGE, lw=1.2, ls=(0, (3, 2)), zorder=3)
        ax.text(x - 0.05, -0.85, lab, ha="right", fontsize=7.8, color=ORANGE)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    save(fig, "fig7_gantt.png")


for f in (fig_split, fig_litmap, fig_greedy, fig_dense, fig_method, fig_flow, fig_gantt):
    f()
print("ok")
