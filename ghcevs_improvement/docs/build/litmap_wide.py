"""Landscape (16:9) literature map for a slide: 4 theme columns -> leaves open -> gap -> this study."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

import litmap as L  # reuses THEMES, REFN, colours, fonts

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, MUTED, USE = L.INK, L.INK2, L.MUTED, L.USE
BLUE, ORANGE = L.BLUE, L.ORANGE
rbox = L.rbox


def arrow(ax, p, q, col=MUTED, lw=1.1, ms=9, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw, zorder=0,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def short(who):
    return who.replace(" et al.", " et al.").replace("★", "").strip()


def main():
    W, H = 13.33, 6.55
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    m, gap = 0.1, 0.1
    right_w = 2.95
    cw = (W - 2 * m - 3 * gap - right_w - 0.35) / 4
    top = H - 0.45
    head_h = 0.5
    open_h, open_y = 0.55, 0.08
    LH = 0.163

    # topic strip
    tw = 4 * cw + 3 * gap
    rbox(ax, m, top, tw, 0.38, "#f3f2ee", INK2, lw=1.0)
    ax.text(m + tw / 2, top + 0.19, "TOPIC: graph problems solved by vertex splitting  —  "
            "a vertex is replaced by copies so it can belong to several groups",
            ha="center", va="center", fontsize=10.5, color=INK, fontweight="bold")

    for i, (tag, title, col, groups, open_msg) in enumerate(L.THEMES):
        x = m + i * (cw + gap)
        n = sum(len(g[1]) for g in groups)
        hy = top - 0.1 - head_h
        rbox(ax, x, hy, cw, head_h, col, col, alpha=0.18)
        rbox(ax, x, hy, cw, head_h, "none", col, lw=1.3)
        ax.text(x + 0.08, hy + head_h - 0.13, f"{tag}  ·  {n} papers", fontsize=7.6, fontweight="bold",
                va="center", color=INK2)
        ax.text(x + 0.08, hy + 0.16, title.replace(chr(10), ' '), fontsize=10, fontweight="bold", va="center", color=INK)
        body_top = hy - 0.06
        body_bot = open_y + open_h + 0.12
        rbox(ax, x, body_bot, cw, body_top - body_bot, "white", col, lw=1.0)
        y = body_top - 0.2
        for gname, papers in groups:
            ax.text(x + 0.08, y, gname.upper(), fontsize=7.6, fontweight="bold", va="center",
                    color=col if col != L.YELLOW else "#a87100")
            y -= 0.08
            ax.plot([x + 0.08, x + cw - 0.08], [y, y], color=col, lw=0.6, alpha=0.6)
            y -= LH * 0.85
            for key, who, note, use in papers:
                star = "★" in who
                ax.text(x + 0.08, y, f"[{L.REFN[key]}]", fontsize=7.4, color=MUTED, va="center")
                t = ax.text(x + 0.36, y, short(who) + (" ★" if star else ""), fontsize=8.2, va="center",
                            color=INK, fontweight="bold" if star else "normal")
                bb = t.get_window_extent(renderer=fig.canvas.get_renderer()).transformed(ax.transData.inverted())
                tn = ax.text(bb.x1 + 0.05, y, "· " + note, fontsize=7.5, color=INK2, va="center")
                bn = tn.get_window_extent(renderer=fig.canvas.get_renderer()).transformed(ax.transData.inverted())
                if bn.x1 > x + cw - 0.06:  # too long: move the note to its own line
                    tn.remove()
                    y -= LH * 0.78
                    ax.text(x + 0.36, y, note, fontsize=7.5, color=INK2, va="center")
                if use:
                    y -= LH * 0.85
                    ax.text(x + 0.36, y, "→ " + use, fontsize=7.6, color=USE, va="center", style="italic",
                            fontweight="bold")
                y -= LH * 1.1
            y -= 0.04
        # leaves open
        rbox(ax, x, open_y, cw, open_h, "#fbfaf7", col, lw=1.0)
        ax.text(x + 0.1, open_y + open_h - 0.13, "LEAVES OPEN", fontsize=6.8, color=MUTED, fontweight="bold", va="center")
        ax.text(x + cw / 2, open_y + 0.2, open_msg, ha="center", va="center", fontsize=7.8,
                color=INK, style="italic", linespacing=1.1)
        arrow(ax, (x + cw / 2, body_bot), (x + cw / 2, open_y + open_h), col=col, lw=1.0, ms=7)

    # right panel: convergence -> gap -> study
    rx = W - m - right_w
    # bus from open boxes to convergence
    bus_y = open_y + open_h / 2
    last_x = m + 3 * (cw + gap) + cw
    arrow(ax, (last_x, bus_y), (rx, bus_y + 0.0), col=INK2, lw=1.4, ms=10)
    ax.text((last_x + rx) / 2, bus_y + 0.12, "all four", ha="center", fontsize=7, color=MUTED)

    def panel(y, h, title, body, fc, ec, tcol, fs=8.6):
        rbox(ax, rx, y, right_w, h, fc, ec, lw=1.8)
        ax.text(rx + right_w / 2, y + h - 0.2, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=tcol)
        ax.text(rx + right_w / 2, y + (h - 0.35) / 2, body, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.3)

    panel(open_y, 1.45, "CONVERGENCE",
          "Splitting is well defined (T1, T2),\nquality can be measured (T3),\nand RL now solves partitioning (T4)\n— but nobody has joined them.",
          "#f3f2ee", INK2, INK2)
    panel(open_y + 1.75, 1.7, "RESEARCH GAP",
          "No learned method for any\nvertex-splitting problem;\nno method shared across targets;\nno splitting heuristic tested\nagainst the optimum.",
          "#fff3ea", ORANGE, USE)
    panel(open_y + 3.75, 1.95, "THIS STUDY",
          "One RL agent that learns WHERE\na local search should act,\nfor several splitting problems\n(CEVS → 2-club → split-only),\ntested at equal budgets against\nunguided search and the optimum.",
          "#eef3fa", BLUE, BLUE)
    arrow(ax, (rx + right_w / 2, open_y + 1.45), (rx + right_w / 2, open_y + 1.75), col=INK2, lw=1.4, ms=10)
    arrow(ax, (rx + right_w / 2, open_y + 3.45), (rx + right_w / 2, open_y + 3.75), col=INK2, lw=1.4, ms=10)
    ax.text(rx + right_w, top + 0.19, "[n] reference no.   ★ core paper   → how we use it",
            ha="right", va="center", fontsize=7.6, color=INK2)

    out = os.path.join(HERE, "fig", "slide2_literature_map.png")
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(out.replace(".png", ".pdf"), facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
