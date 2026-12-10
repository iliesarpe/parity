"""Draw the PARITY logo: two hexagonal wheel graphs, the group R on the left and the group B on the
right, colored along the viridis colormap, and the links between them that PARITY inserts.

The graph is a real instance. Each group is a wheel on a flat-top hexagon (6 vertices on a cycle,
each joined to the center). R and B are not linked. PARITY with budget 3, the uniform importance
distribution and the simple random walk inserts its links at the three red vertices that face B
(the red nodes with the largest decrease of the stay probability); the blue nodes are indexed so
that the vertex facing R comes first, and PARITY links every red node to the first blue node it
is not yet linked to. The three links form the chevron of the logo.

Writes docs/logo-light.svg and docs/logo-dark.svg (for the light and dark themes of GitHub).
Usage (from the root of the repository): python docs/make_logo.py
"""
import math
import os
import sys

import networkx as nx
from matplotlib import cm
from matplotlib.colors import to_hex

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
from parity import parity  # noqa: E402

BUDGET = 3
R_HEX = 1.0                 # circumradius of a hexagon
D = 1.85                    # distance of the hexagon centers from the middle
W, H, PAD = 640, 280, 24    # canvas
# viridis range of each theme: no pale yellow on white, no dark purple on black
THEMES = {"light": (0.0, 0.86, 0.38), "dark": (0.22, 1.0, 0.55)}  # (start, end, opacity of the edges)


def instance():
    """The two wheels, R = nodes 0-6 (left), B = nodes 7-13 (right), with coordinates.
    Red vertices facing B: the angles 0, 60 and -60 degrees; the first blue node (7) is the
    vertex at 180 degrees, facing R."""
    G = nx.Graph()
    pos, colors = {}, []
    red_angles = [0, 60, -60, 120, 180, 240]
    blue_angles = [180, 120, 240, 60, 0, -60]
    for g, (cx, angles, color) in enumerate([(-D, red_angles, 'red'), (D, blue_angles, 'blue')]):
        base = 7 * g
        for k, a in enumerate(angles):
            pos[base + k] = (cx + R_HEX * math.cos(math.radians(a)), R_HEX * math.sin(math.radians(a)))
        pos[base + 6] = (cx, 0.0)
        colors += [color] * 7
        ring = sorted(range(6), key=lambda k: angles[k] % 360)
        for i in range(6):
            G.add_edge(base + ring[i], base + ring[(i + 1) % 6])
            G.add_edge(base + ring[i], base + 6)
    return G, pos, colors


def to_canvas(pos):
    xs = [x for x, _ in pos.values()]
    ys = [y for _, y in pos.values()]
    s = min((W - 2 * PAD) / (max(xs) - min(xs)), (H - 2 * PAD) / (max(ys) - min(ys)))
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    return {v: (W / 2 + s * (x - cx), H / 2 - s * (y - cy)) for v, (x, y) in pos.items()}


def svg(theme, G, links, pos):
    lo, hi, alpha = THEMES[theme]
    xmin = min(x for x, _ in pos.values())
    xmax = max(x for x, _ in pos.values())

    def color(x):
        return to_hex(cm.viridis(lo + (hi - lo) * (x - xmin) / (xmax - xmin)))

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">', '<defs>']
    for i, (u, v) in enumerate(links):
        (x1, y1), (x2, y2) = pos[u], pos[v]
        out.append(f'<linearGradient id="link{i}" gradientUnits="userSpaceOnUse" x1="{x1:.1f}" y1="{y1:.1f}" '
                   f'x2="{x2:.1f}" y2="{y2:.1f}"><stop offset="0" stop-color="{color(x1)}"/>'
                   f'<stop offset="1" stop-color="{color(x2)}"/></linearGradient>')
    out.append('</defs>')
    for u, v in G.edges():  # the edges of the two groups
        (x1, y1), (x2, y2) = pos[u], pos[v]
        out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                   f'stroke="{color((x1 + x2) / 2)}" stroke-opacity="{alpha}" stroke-width="6" stroke-linecap="round"/>')
    for i, (u, v) in enumerate(links):  # the links inserted by PARITY
        (x1, y1), (x2, y2) = pos[u], pos[v]
        out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                   f'stroke="url(#link{i})" stroke-width="12" stroke-linecap="round"/>')
    for v in G:
        x, y = pos[v]
        r = 19 if v % 7 == 6 else 15  # the centers of the wheels are larger
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color(x)}"/>')
    out.append('</svg>')
    return "\n".join(out) + "\n"


def main():
    G, pos, colors = instance()
    A = nx.adjacency_matrix(G, nodelist=range(G.number_of_nodes()))
    links, _ = parity(A, colors, BUDGET, imp_dist='uniform')
    assert sorted(links) == [(0, 7), (1, 7), (2, 7)], links  # the three red vertices facing B
    canvas = to_canvas(pos)
    for theme in THEMES:
        path = os.path.join(ROOT, "docs", "logo-%s.svg" % theme)
        with open(path, "w") as f:
            f.write(svg(theme, G, links, canvas))
        print("wrote", path)


if __name__ == "__main__":
    main()
