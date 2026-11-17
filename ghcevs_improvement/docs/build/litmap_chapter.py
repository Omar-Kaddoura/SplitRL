"""Chapter version (publication years as in the MDPI reference list) of the full literature review map (Creswell-style): topic -> themes -> sub-groups -> papers -> gap -> this study."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
REFN = json.load(open(os.path.join(HERE, os.environ.get("REFNUMS", "refnums.json"))))
for f in ["Arial Narrow.ttf", "Arial Narrow Bold.ttf", "Arial Narrow Italic.ttf", "Arial Narrow Bold Italic.ttf"]:
    font_manager.fontManager.addfont("/System/Library/Fonts/Supplemental/" + f)
plt.rcParams["font.family"] = ["Arial Narrow", "DejaVu Sans"]

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#4a3aa7"
USE = "#c4501f"  # darker orange for "used as" text (readable on white)

THEMES = [
    ("Theme 1", "Editing + splitting\nfor clustering", BLUE, [
        ("Foundations (no overlap)", [
            ("bendor", "Ben-Dor et al. 1999", "cluster editing for gene data", None),
            ("shamir", "Shamir et al. 2004", "cluster editing is NP-hard", None),
            ("bansal", "Bansal et al. 2004", "correlation clustering", None)]),
        ("Overlap: models and theory", [
            ("fellows", "Fellows et al. 2011", "first overlap model", None),
            ("cevs", "Abu-Khzam et al. 2018 ★", "defines CEVS and splitting; FPT", "our problem 1"),
            ("arrighi", "Arrighi et al. 2023", "overlapping communities", None),
            ("bentert", "Bentert et al. 2024", "7-approx., permissive splitting", None),
            ("bicluster", "Abu-Khzam et al. 2025", "bicluster editing + splitting", None)]),
        ("Practical heuristics", [
            ("ghcevs", "Abu-Khzam et al. 2021 ★", "GHCEVS: greedy rules", "our main baseline"),
            ("twoclub", "Abu-Khzam et al. 2024 ★", "2CCEDVS: 2-clubs + splitting", "baseline, problem 2"),
            ("bonchi", "Bonchi et al. 2013", "overlapping CC, local search", None),
            ("chagas", "Chagas et al. 2019", "hybrid metaheuristic", None),
            ("uno", "Uno et al. 2017", "data polishing (used by GHCEVS)", None)]),
    ], "Only hand-made heuristics;\nnever compared with the optimum"),
    ("Theme 2", "Pure splitting,\nmany targets", AQUA, [
        ("Complexity", [
            ("faria", "Faria et al. 2001", "splitting number is NP-complete", None),
            ("firbas24", "Firbas et al. 2024", "split-only clustering", "our problem 3"),
            ("firbassorge", "Firbas & Sorge 2024 ★", "splitting to any hereditary class", "our general framing"),
            ("gaikwad", "Gaikwad et al. 2025", "splitting into graph classes", None),
            ("jana", "Jana et al. 2026", "cographs, chordal graphs", None)]),
        ("Graph drawing", [
            ("eades", "Eades & de Mendonça 1996", "splitting in spring layouts", None),
            ("nollenburg", "Nöllenburg et al. 2023 ★", "planarization by splitting", "future work"),
            ("gronemann", "Gronemann et al. 2024", "splitting to outerplanarity", None),
            ("ahmed22", "Ahmed et al. 2023a", "bipartite splitting, FPT", None),
            ("ahmed23", "Ahmed et al. 2023b", "2-layer drawings", None)]),
        ("Other uses", [
            ("paik", "Paik et al. 1998", "DAGs in circuit design", None),
            ("epasto17", "Epasto et al. 2017", "ego-splitting at web scale", None),
            ("epasto19", "Epasto & Perozzi 2019", "persona embeddings", None)]),
    ], "Same operation, many uses;\nall theory or one-target rules"),
    ("Theme 3", "Exact methods,\nbenchmarks, bounds", YELLOW, [
        ("Exact solvers (no splitting)", [
            ("bocker", "Böcker et al. 2011", "exact cluster editing", None),
            ("blasius", "Bläsius et al. 2022", "branch-and-bound", None)]),
        ("Benchmarks and data", [
            ("pace", "Kellerhals et al. 2021", "PACE 2021 instances", "our real test set"),
            ("lfr08", "Lancichinetti et al. 2008", "LFR benchmark", None),
            ("lfr09", "Lancichinetti & Fortunato 2009", "overlapping LFR", "our test graphs"),
            ("netrepo", "Rossi & Ahmed 2015", "Network Repository", "bio graphs (2-club)")]),
        ("Bounds and metrics", [
            ("veldt", "Veldt 2021", "practical lower bounds", None),
            ("amigo", "Amigó et al. 2009", "FBCubed metric", "our quality metric")]),
    ], "Tools to judge quality;\nnone built for splitting"),
    ("Theme 4", "RL for graph\noptimization", VIOLET, [
        ("Build a solution", [
            ("dai", "Dai et al. 2017", "S2V-DQN", None),
            ("kool", "Kool et al. 2019", "attention model, routing", None)]),
        ("Improve a solution", [
            ("eco", "Barrett et al. 2020 ★", "ECO-DQN: reversible moves", "our MDP template")]),
        ("Partitioning", [
            ("li", "Li et al. 2025 ★", "multicut: bilevel GNN, D3QN", "our network template")]),
        ("Survey", [
            ("bengio", "Bengio et al. 2021", "ML for optimization survey", None)]),
    ], "RL works for partitioning;\nnever applied to splitting"),
]


def rbox(ax, x, y, w, h, fc, ec, lw=1.0, alpha=1.0, r=0.06, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=z))


def arrow(ax, p, q, col=MUTED, lw=1.0, ms=8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw, zorder=0,
                                 shrinkA=0, shrinkB=0))


def main():
    W, H = 7.4, 10.2
    CUT = 0.6
    fig = plt.figure(figsize=(W, H - CUT))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(CUT, H); ax.axis("off")

    # --- topic
    tx, ty, tw, th = 0.9, 9.55, W - 1.8, 0.52
    rbox(ax, tx, ty, tw, th, "#f3f2ee", INK2, lw=1.2)
    ax.text(W / 2, ty + 0.33, "TOPIC: graph problems solved by vertex splitting", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color=INK)
    ax.text(W / 2, ty + 0.13, "replace a vertex by copies so it can belong to several groups (clusters, 2-clubs, planar pieces, …)",
            ha="center", va="center", fontsize=8.6, color=INK2)

    m, gap = 0.12, 0.1
    cw = (W - 2 * m - 3 * gap) / 4
    head_top, head_h = 9.2, 0.62
    open_y, open_h = 2.42, 0.62
    LH = 0.142  # line height (inches)

    for i, (tag, title, col, groups, open_msg) in enumerate(THEMES):
        x = m + i * (cw + gap)
        n = sum(len(g[1]) for g in groups)
        # connector from topic
        arrow(ax, (W / 2 + (x + cw / 2 - W / 2) * 0.55, ty), (x + cw / 2, head_top), col=MUTED, lw=0.9)
        # column background
        rbox(ax, x, open_y + open_h + 0.08, cw, head_top - head_h - (open_y + open_h + 0.08) - 0.06, "white", col, lw=1.0, alpha=1)
        # header
        rbox(ax, x, head_top - head_h, cw, head_h, col, col, alpha=0.18)
        rbox(ax, x, head_top - head_h, cw, head_h, "none", col, lw=1.3)
        ax.text(x + 0.08, head_top - 0.14, f"{tag}  ·  {n} papers", fontsize=8, color=INK2, va="center", fontweight="bold")
        ax.text(x + 0.08, head_top - 0.39, title, fontsize=10.2, color=INK, va="center", fontweight="bold", linespacing=1.05)
        # groups
        y = head_top - head_h - 0.22
        for gname, papers in groups:
            ax.text(x + 0.08, y, gname.upper(), fontsize=7.3, color=col if col != YELLOW else "#a87100",
                    fontweight="bold", va="center")
            y -= 0.05
            ax.plot([x + 0.08, x + cw - 0.08], [y, y], color=col, lw=0.6, alpha=0.6)
            y -= LH * 0.95
            for key, who, note, use in papers:
                star = "★" in who
                ax.text(x + 0.08, y, f"[{REFN[key]}]", fontsize=7.6, color=MUTED, va="center")
                ax.text(x + 0.33, y, who, fontsize=8.1, color=INK, va="center", fontweight="bold" if star else "normal")
                y -= LH * 0.92
                ax.text(x + 0.33, y, note, fontsize=7.6, color=INK2, va="center")
                if use:
                    y -= LH * 0.92
                    ax.text(x + 0.33, y, "→ " + use, fontsize=7.6, color=USE, va="center", style="italic", fontweight="bold")
                y -= LH * 1.25
            y -= 0.1
        # open box
        rbox(ax, x, open_y, cw, open_h, "#fbfaf7", col, lw=1.0)
        ax.text(x + cw / 2, open_y + open_h - 0.13, "LEAVES OPEN", ha="center", va="center", fontsize=7,
                color=MUTED, fontweight="bold")
        ax.text(x + cw / 2, open_y + 0.23, open_msg, ha="center", va="center", fontsize=8.2,
                color=INK, style="italic", linespacing=1.15)

    # --- gap
    gx, gy, gw, gh = 0.75, 1.5, W - 1.5, 0.62
    for i in range(4):
        x = m + i * (cw + gap) + cw / 2
        arrow(ax, (x, open_y), (W / 2 + (x - W / 2) * 0.6, gy + gh), col=MUTED, lw=1.0)
    rbox(ax, gx, gy, gw, gh, "#fff3ea", ORANGE, lw=1.8)
    ax.text(W / 2, gy + gh - 0.17, "RESEARCH GAP", ha="center", va="center", fontsize=10.5, fontweight="bold", color=USE)
    ax.text(W / 2, gy + 0.22, "No learned method for any vertex-splitting problem, no method shared across splitting targets,\n"
            "and no test of splitting heuristics against the optimum.", ha="center", va="center", fontsize=8.6, color=INK,
            linespacing=1.2)

    # --- this study
    sx, sy, sw, sh = 0.75, 0.66, W - 1.5, 0.62
    arrow(ax, (W / 2, gy), (W / 2, sy + sh), col=INK2, lw=1.3, ms=10)
    rbox(ax, sx, sy, sw, sh, "#eef3fa", BLUE, lw=1.8)
    ax.text(W / 2, sy + sh - 0.17, "THIS STUDY", ha="center", va="center", fontsize=10.5, fontweight="bold", color=BLUE)
    ax.text(W / 2, sy + 0.22, "One RL agent that learns where a local search should act, for overlapping clustering by splitting\n"
            "(CEVS → 2-club → split-only), tested at equal budgets against unguided search and the optimum.",
            ha="center", va="center", fontsize=8.6, color=INK, linespacing=1.2)

    # key, in the free space at the bottom of the Theme 4 column
    kx, ky = m + 3 * (cw + gap) + 0.1, open_y + open_h + 0.3
    rbox(ax, kx, ky, cw - 0.2, 1.0, "#f7f6f2", "none")
    ax.text(kx + 0.1, ky + 0.82, "HOW TO READ", fontsize=7.3, fontweight="bold", color=INK2, va="center")
    ax.text(kx + 0.1, ky + 0.6, "[n]  reference number", fontsize=7.8, color=INK2, va="center")
    ax.text(kx + 0.1, ky + 0.4, "★  core reference (bold)", fontsize=7.8, color=INK2, va="center")
    ax.text(kx + 0.1, ky + 0.2, "→  how this project uses it", fontsize=7.8, color=USE, va="center", style="italic", fontweight="bold")
    out = os.path.join(HERE, "fig", os.environ.get("MAPOUT", "fig2_litmap_full.png"))
    fig.savefig(out, dpi=240, facecolor="white")
    fig.savefig(out.replace(".png", ".pdf"), facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
