#!/usr/bin/env python3
"""Standalone polished microservice dependency graph for IEEE TNSM.

Outputs:
  docs/figures/microservice-dependency-graph.{png,pdf}
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Wedge
from matplotlib.patches import ConnectionStyle

OUT_DIR = Path(__file__).resolve().parent

EDGE = "#0F766E"
CLOUD = "#C2410C"
FLEX = "#A16207"
EDGE_FILL = "#5EEAD4"
CLOUD_FILL = "#FDBA74"
FLEX_FILL = "#FCD34D"
INK = "#0F172A"
CHORD = "#64748B"
RING = "#E2E8F0"


def label_lines(name: str) -> str:
    """Print-friendly two-line labels."""
    return {
        "Frontend": "Frontend",
        "Cart": "Cart",
        "Recommendation": "Recommendation",
        "Redis Cart": "Redis Cart",
        "Checkout": "Checkout",
        "Payment": "Payment",
        "Product Catalog": "Product\nCatalog",
        "Currency": "Currency",
        "Shipping": "Shipping",
        "Email": "Email",
        "Advertising": "Advertising",
        "TeaStore WebUI": "TeaStore\nWebUI",
        "TeaStore Auth": "TeaStore\nAuth",
        "TeaStore Image": "TeaStore\nImage",
        "TeaStore Registry": "TeaStore\nRegistry",
        "TeaStore Persistence": "TeaStore\nPersistence",
        "TeaStore DB": "TeaStore\nDB",
    }.get(name, name)


def circular_positions(names: list[str], radius: float, start: float = math.pi / 2) -> dict:
    n = len(names)
    return {
        name: (
            radius * math.cos(start - 2 * math.pi * i / n),
            radius * math.sin(start - 2 * math.pi * i / n),
        )
        for i, name in enumerate(names)
    }


def node_angle_deg(index: int, n: int) -> float:
    """Matplotlib polar degrees (CCW from +x) for rim index."""
    return 90.0 - 360.0 * index / n


def chord_rad(u: str, v: str, rim: list[str]) -> float:
    i, j = rim.index(u), rim.index(v)
    n = len(rim)
    dist = min((i - j) % n, (j - i) % n)
    return 0.05 + 0.20 * (dist / (n / 2.0))


def draw_chord(ax, p0, p1, *, rad: float, alpha: float, lw: float) -> None:
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            connectionstyle=ConnectionStyle.Arc3(rad=rad),
            arrowstyle="-",
            color=CHORD,
            alpha=alpha,
            linewidth=lw,
            mutation_scale=1,
            zorder=1,
            capstyle="round",
        )
    )


def main() -> None:
    nodes = {
        "Frontend": "edge",
        "Cart": "edge",
        "Recommendation": "edge",
        "Redis Cart": "edge",
        "Currency": "flex",
        "Shipping": "flex",
        "Advertising": "flex",
        "Email": "flex",
        "Checkout": "cloud",
        "Payment": "cloud",
        "Product Catalog": "cloud",
        "TeaStore WebUI": "edge",
        "TeaStore Auth": "edge",
        "TeaStore Image": "edge",
        "TeaStore Registry": "cloud",
        "TeaStore Persistence": "cloud",
        "TeaStore DB": "cloud",
    }

    edges = [
        ("Frontend", "Cart"),
        ("Frontend", "Recommendation"),
        ("Frontend", "Product Catalog"),
        ("Frontend", "Currency"),
        ("Frontend", "Checkout"),
        ("Frontend", "Shipping"),
        ("Frontend", "Advertising"),
        ("Cart", "Redis Cart"),
        ("Recommendation", "Product Catalog"),
        ("Checkout", "Cart"),
        ("Checkout", "Product Catalog"),
        ("Checkout", "Payment"),
        ("Checkout", "Shipping"),
        ("Checkout", "Email"),
        ("Checkout", "Currency"),
        ("TeaStore WebUI", "TeaStore Auth"),
        ("TeaStore WebUI", "TeaStore Image"),
        ("TeaStore WebUI", "TeaStore Persistence"),
        ("TeaStore WebUI", "TeaStore Registry"),
        ("TeaStore Auth", "TeaStore Registry"),
        ("TeaStore Auth", "TeaStore Persistence"),
        ("TeaStore Image", "TeaStore Registry"),
        ("TeaStore Image", "TeaStore Persistence"),
        ("TeaStore Persistence", "TeaStore Registry"),
        ("TeaStore Persistence", "TeaStore DB"),
        ("Frontend", "TeaStore WebUI"),
    ]

    rim = [
        "Frontend",
        "Cart",
        "Recommendation",
        "Redis Cart",
        "Currency",
        "Shipping",
        "Advertising",
        "Email",
        "Checkout",
        "Payment",
        "Product Catalog",
        "TeaStore WebUI",
        "TeaStore Auth",
        "TeaStore Image",
        "TeaStore Registry",
        "TeaStore Persistence",
        "TeaStore DB",
    ]

    r_nodes = 1.0
    pos = circular_positions(rim, radius=r_nodes)
    n = len(rim)
    step = 360.0 / n

    g = nx.DiGraph()
    for name, loc in nodes.items():
        g.add_node(name, loc=loc)
    g.add_edges_from(edges)
    degree = dict(g.degree())
    max_deg = max(degree.values())

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "figure.dpi": 160,
            "savefig.dpi": 400,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(7.6, 7.8))

    # App sector bands (Boutique: indices 0–10, TeaStore: 11–16)
    # Wedge angles are CCW from +x; our rim is clockwise from top.
    bout_theta1 = node_angle_deg(10, n) - 0.5 * step
    bout_theta2 = node_angle_deg(0, n) + 0.5 * step
    tea_theta1 = node_angle_deg(16, n) - 0.5 * step
    tea_theta2 = node_angle_deg(11, n) + 0.5 * step

    ax.add_patch(
        Wedge(
            (0, 0),
            r_nodes + 0.42,
            bout_theta1,
            bout_theta2,
            width=0.42,
            facecolor="#DBEAFE",
            edgecolor="none",
            alpha=0.45,
            zorder=0,
        )
    )
    ax.add_patch(
        Wedge(
            (0, 0),
            r_nodes + 0.42,
            tea_theta1,
            tea_theta2,
            width=0.42,
            facecolor="#D1FAE5",
            edgecolor="none",
            alpha=0.45,
            zorder=0,
        )
    )

    # Structural rings
    ax.add_patch(Circle((0, 0), r_nodes, fill=False, ec=RING, lw=16, alpha=0.65, zorder=0))
    ax.add_patch(Circle((0, 0), r_nodes, fill=False, ec="#CBD5E1", lw=1.15, zorder=0))

    def app_badge(angle_deg: float, text: str, fc: str, ec: str, width: float) -> None:
        """Place an app label outside the rim, clear of service names."""
        rad = math.radians(angle_deg)
        bx = 1.58 * math.cos(rad)
        by = 1.58 * math.sin(rad)
        ax.add_patch(
            FancyBboxPatch(
                (bx - width / 2, by - 0.07),
                width,
                0.14,
                boxstyle="round,pad=0.01,rounding_size=0.035",
                facecolor=fc,
                edgecolor=ec,
                linewidth=0.85,
                zorder=6,
                alpha=0.96,
            )
        )
        ax.text(
            bx,
            by,
            text,
            ha="center",
            va="center",
            fontsize=7.0,
            color=ec,
            fontweight="bold",
            zorder=7,
        )

    # Angles chosen in label gaps (Boutique right arc, TeaStore left arc)
    app_badge(18.0, "Online Boutique", "#EFF6FF", "#1D4ED8", width=0.72)
    app_badge(215.0, "TeaStore", "#ECFDF5", "#047857", width=0.48)

    # Dependency chords
    for u, v in edges:
        w = 0.55 + 1.15 * ((degree[u] + degree[v]) / (2 * max_deg))
        a = 0.16 + 0.28 * ((degree[u] + degree[v]) / (2 * max_deg))
        draw_chord(ax, pos[u], pos[v], rad=chord_rad(u, v, rim), alpha=min(a, 0.42), lw=w)

    # Service nodes
    fill = {"edge": EDGE_FILL, "cloud": CLOUD_FILL, "flex": FLEX_FILL}
    edge_c = {"edge": EDGE, "cloud": CLOUD, "flex": FLEX}
    for name in rim:
        loc = nodes[name]
        x, y = pos[name]
        size = 0.078 + 0.050 * (degree[name] / max_deg)
        ax.add_patch(
            Circle(
                (x, y),
                size,
                facecolor=fill[loc],
                edgecolor=edge_c[loc],
                linewidth=1.55,
                zorder=3,
            )
        )
        ax.add_patch(
            Circle(
                (x, y),
                size * 0.38,
                facecolor="white",
                edgecolor="none",
                alpha=0.40,
                zorder=4,
            )
        )

    # Radial labels outside the ring (kept inside app-badge radius)
    for i, name in enumerate(rim):
        ang = math.radians(node_angle_deg(i, n))
        lx = (r_nodes + 0.18) * math.cos(ang)
        ly = (r_nodes + 0.18) * math.sin(ang)
        deg = math.degrees(ang)
        if -90.0 <= deg <= 90.0:
            rotation, ha = deg, "left"
        else:
            rotation, ha = deg + 180.0, "right"
        ax.text(
            lx,
            ly,
            label_lines(name),
            ha=ha,
            va="center",
            fontsize=6.8,
            color=INK,
            rotation=rotation,
            rotation_mode="anchor",
            linespacing=0.92,
            zorder=5,
        )

    legend = [
        mpatches.Patch(
            facecolor=EDGE_FILL, edgecolor=EDGE, linewidth=1.35, label="Edge-preferred"
        ),
        mpatches.Patch(
            facecolor=CLOUD_FILL, edgecolor=CLOUD, linewidth=1.35, label="Cloud-preferred"
        ),
        mpatches.Patch(
            facecolor=FLEX_FILL, edgecolor=FLEX, linewidth=1.35, label="Unconstrained"
        ),
        Line2D([0], [0], color=CHORD, lw=1.5, alpha=0.75, label="RPC / data dependency"),
    ]
    leg = ax.legend(
        handles=legend,
        loc="lower center",
        ncol=2,
        frameon=True,
        fancybox=False,
        edgecolor="#CBD5E1",
        framealpha=0.97,
        fontsize=8.0,
        bbox_to_anchor=(0.5, -0.045),
        borderpad=0.55,
        handlelength=1.35,
        columnspacing=1.15,
    )
    leg.get_frame().set_linewidth(0.8)

    ax.set_xlim(-1.88, 1.88)
    ax.set_ylim(-1.98, 1.88)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout(pad=0.25)

    png = OUT_DIR / "microservice-dependency-graph.png"
    pdf = OUT_DIR / "microservice-dependency-graph.pdf"
    fig.savefig(png, bbox_inches="tight", facecolor="white", pad_inches=0.10)
    fig.savefig(pdf, bbox_inches="tight", facecolor="white", pad_inches=0.10)
    plt.close(fig)
    print(f"wrote {png}")
    print(f"wrote {pdf}")


if __name__ == "__main__":
    main()
