import os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GRAY, LBLUE, LORANGE = "#2a78d6", "#eb6834", "#a9a8a2", "#8fb8ea", "#f4a882"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8984", "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2})
fig, axs = plt.subplots(1, 3, figsize=(13.3, 4.4), gridspec_kw={"width_ratios": [1, 1.25, 1.25], "wspace": 0.35})

def bars(ax, labels, vals, cols, fmt, top):
    xs = range(len(vals))
    ax.bar(xs, vals, 0.62, color=cols, zorder=2)
    for x, v in zip(xs, vals):
        ax.text(x, v + top * 0.02, fmt.format(v), ha="center", va="bottom", fontsize=10, color=INK, fontweight="bold")
    ax.set_xticks(list(xs)); ax.set_xticklabels(labels, fontsize=9)
    ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_ylim(0, top)

a = axs[0]
bars(a, ["random\n35.7 steps", "greedy\n18.3 steps", "learned\n14.8 steps"], [11.7, 86.7, 90.0], [GRAY, ORANGE, BLUE], "{:.0f}%", 110)
a.set_ylabel("graphs solved optimally (%)")
a.set_title("M1 · tiny graphs (60, optimum known)", loc="left", fontsize=10.5, color=INK)
a.set_xlabel("steps until the optimum is first reached (below each bar)", fontsize=8.5)

b = axs[1]
bars(b, ["greedy\n1 player", "learned\n1 player", "greedy\nteam of 10", "learned\nteam of 10"], [3.01, 3.29, 1.76, 1.33],
     [ORANGE, BLUE, ORANGE, BLUE], "{:.2f}%", 4.2)
b.set_ylabel("% above best known (lower = better)")
b.set_title("M2 · dense graphs (115 test graphs)", loc="left", fontsize=10.5, color=INK)
b.text(0.5, 3.75, "tie (p = 0.68)", ha="center", fontsize=9, color=INK2)
b.text(2.55, 2.45, "team of 10:\nlearned wins (p = 0.0003)", ha="center", fontsize=9, color=BLUE, fontweight="bold")

c = axs[2]
bars(c, ["greedy\nseeds", "greedy\ndiverse", "learned\n+ noise", "learned\nsnapshots"], [0.73, 0.64, 0.64, 0.32],
     [ORANGE, LORANGE, LBLUE, BLUE], "{:.2f}%", 1.02)
c.set_ylabel("% above best of the 4 teams")
c.set_title("Fairness check · same 115 graphs", loc="left", fontsize=10.5, color=INK)
c.text(1.5, 0.9, "10 learned snapshots beat\n10 different greedy players (p = 0.0009)", ha="center", fontsize=8.6, color=BLUE, fontweight="bold")
out = os.path.join(HERE, "fig", "prelim_results.png")
fig.savefig(out, dpi=250, bbox_inches="tight", facecolor="white"); fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight")
print(out)
