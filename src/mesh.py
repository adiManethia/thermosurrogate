"""
Step 1: geometry and meshing.

A plate [0, 1] x [0, 0.5] with cooling channels (holes) cut out of it.
The shape is described by a signed distance function (SDF), and a triangle
mesh is grown inside it with the DistMesh idea (Persson & Strang, 2004):
treat mesh edges as springs, let them relax, push escaped nodes back inside.

Sign convention: sdf < 0 inside the material, 0 on the boundary, > 0 outside.


"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import Delaunay

LX, LY = 1.0, 0.5                 # plate size (dimensionless)
INTERIOR, HEATED, WALL, HOLE = 0, 1, 2, 3   # node / edge tags


# ---------------------------------------------------------------- geometry
def sdf_rectangle(p):
    """Exact inside the plate, which is where we need it to be exact."""
    x, y = p[:, 0], p[:, 1]
    return -np.minimum.reduce([x, LX - x, y, LY - y])


def sdf_capsule(p, a, b, r):
    """Distance to segment a-b, minus r. If a == b this is a circle."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip((p - a) @ ab / max(ab @ ab, 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1) - r


@dataclass
class Plate:
    """holes: list of (a, b, r). A circle has a == b, a slot has a != b."""
    holes: list

    def hole_distance(self, p):
        """Distance to the nearest hole surface (positive in the material)."""
        if not self.holes:                  # plain plate, used to validate fem.py
            return np.full(len(p), np.inf)
        return np.min([sdf_capsule(p, *h) for h in self.holes], axis=0)

    def sdf(self, p):
        # Boolean subtraction "plate minus holes" is a max of two SDFs.
        return np.maximum(sdf_rectangle(p), -self.hole_distance(p))


def random_plate(rng, kind="circle", n_holes=None, gap=0.05):
    """Rejection sampling: keep `gap` between holes and to the plate edges."""
    n_holes = n_holes or int(rng.integers(1, 4))
    while True:
        holes = []
        for _ in range(200):
            r = rng.uniform(0.05, 0.09)
            c = rng.uniform([0, 0], [LX, LY])
            half = np.zeros(2)
            if kind == "slot":
                angle = rng.uniform(0, np.pi)
                half = rng.uniform(0.04, 0.08) * np.array([np.cos(angle), np.sin(angle)])
            a, b = c - half, c + half
            ends = np.array([a, b])
            if np.any(sdf_rectangle(ends) > -(r + gap)):
                continue                                   # too close to an edge
            s = np.linspace(0, 1, 20)[:, None]
            axis = a + s * (b - a)
            if any(sdf_capsule(axis, *h).min() < r + gap for h in holes):
                continue                                   # too close to a hole
            holes.append((a, b, r))
            if len(holes) == n_holes:
                return Plate(holes)


# ----------------------------------------------------------------- meshing
@dataclass
class Mesh:
    nodes: np.ndarray       # (N, 2) coordinates
    tris: np.ndarray        # (T, 3) node indices, counter-clockwise
    bedges: np.ndarray      # (B, 2) boundary edges
    bedge_tag: np.ndarray   # (B,)   HEATED / WALL / HOLE
    node_tag: np.ndarray    # (N,)   INTERIOR / HEATED / WALL / HOLE


def signed_area(p, t):
    d1, d2 = p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]
    return 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])


def quality(p, t):
    """4*sqrt(3)*area / sum(edge^2): 1 = equilateral, 0 = degenerate."""
    e2 = sum(np.sum((p[t[:, i]] - p[t[:, j]]) ** 2, axis=1)
             for i, j in ((0, 1), (1, 2), (2, 0)))
    return 4 * np.sqrt(3) * np.abs(signed_area(p, t)) / e2


def unique_edges(t):
    e = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0, return_counts=True)


def _triangulate(p, plate, h):
    """Delaunay fills the convex hull, so drop triangles lying in a hole."""
    t = Delaunay(p).simplices
    t = t[plate.sdf(p[t].mean(axis=1)) < -1e-3 * h]
    return t[np.abs(signed_area(p, t)) > 1e-3 * h * h]


def make_mesh(plate, h_hole=0.025, h_max=0.05, n_iter=200, seed=0):
    """Element size grows from h_hole at the holes to h_max far away."""
    rng = np.random.default_rng(seed)
    size = lambda q: np.minimum(h_hole + 0.2 * np.maximum(plate.hole_distance(q), 0), h_max)

    # 1. Hexagonal grid at the finest size, thinned to match size(x).
    xs = np.arange(0, LX + h_hole, h_hole)
    ys = np.arange(0, LY + h_hole, h_hole * np.sqrt(3) / 2)
    X, Y = np.meshgrid(xs, ys)
    X[1::2] += h_hole / 2
    p = np.column_stack([X.ravel(), Y.ravel()])
    p = p[plate.sdf(p) < 0]
    p = p[rng.random(len(p)) < (h_hole / size(p)) ** 2]
    corners = np.array([[0, 0], [LX, 0], [LX, LY], [0, LY]], float)
    p = p[np.min(np.linalg.norm(p[:, None] - corners, axis=2), axis=1) > 0.3 * h_max]
    p = np.vstack([corners, p])
    n_fix = len(corners)

    best, best_q = None, -1.0
    p_last = np.full_like(p, np.inf)
    for it in range(n_iter):
        # 2. Re-triangulate only when nodes have moved noticeably.
        if np.max(np.linalg.norm(p - p_last, axis=1)) > 0.1 * h_hole:
            p_last = p.copy()
            t = _triangulate(p, plate, h_hole)
            edges, _ = unique_edges(t)

        # 3. Springs: push only (never pull), so nodes spread and fill the shape.
        vec = p[edges[:, 0]] - p[edges[:, 1]]
        length = np.linalg.norm(vec, axis=1)
        want = size(0.5 * (p[edges[:, 0]] + p[edges[:, 1]]))
        want *= 1.2 * np.sqrt(np.sum(length ** 2) / np.sum(want ** 2))
        force = (np.maximum(want - length, 0) / length)[:, None] * vec
        total = np.zeros_like(p)
        np.add.at(total, edges[:, 0], force)
        np.add.at(total, edges[:, 1], -force)
        total[:n_fix] = 0
        p = p + 0.2 * total

        # 4. Nodes that escaped go back along the SDF gradient.
        p = _project(p, plate, plate.sdf(p) > 0, n_fix)

        # 5. The relaxation jitters, so remember the best mesh seen.
        if it >= 50 and it % 10 == 0:
            q, tq = _finish(p, plate, h_hole, n_fix)
            worst = quality(q, tq).min()
            if worst > best_q:
                best, best_q = (q, tq), worst
    return _tag(*best, plate)


def _project(p, plate, mask, n_fix, eps=1e-6):
    p = p.copy()
    mask = mask.copy()
    mask[:n_fix] = False
    for _ in range(3):
        q = p[mask]
        if len(q) == 0:
            break
        d = plate.sdf(q)
        g = np.column_stack([(plate.sdf(q + [eps, 0]) - d) / eps,
                             (plate.sdf(q + [0, eps]) - d) / eps])
        p[mask] = q - (d / np.maximum(np.sum(g ** 2, axis=1), 1e-12))[:, None] * g
    return p


def _finish(p, plate, h, n_fix):
    """Snap mesh-boundary nodes exactly onto the true boundary, then clean up."""
    t = _triangulate(p, plate, h)
    edges, count = unique_edges(t)
    on_boundary = np.zeros(len(p), bool)
    on_boundary[edges[count == 1]] = True
    p = _project(p, plate, on_boundary, n_fix)
    t = _triangulate(p, plate, h)
    used, inverse = np.unique(t, return_inverse=True)   # drop unused nodes
    p, t = p[used], inverse.reshape(-1, 3)
    flip = signed_area(p, t) < 0
    t[flip] = t[flip][:, [0, 2, 1]]
    return p, t


def _tag(p, t, plate):
    """An edge that belongs to exactly one triangle is a boundary edge."""
    edges, count = unique_edges(t)
    be = edges[count == 1]
    mid = p[be].mean(axis=1)
    tag = np.full(len(be), WALL)
    tag[np.abs(mid[:, 0]) < 1e-6] = HEATED
    tag[plate.hole_distance(mid) < -sdf_rectangle(mid)] = HOLE
    node_tag = np.full(len(p), INTERIOR)
    for k in (WALL, HOLE, HEATED):                 # HEATED last: it owns corners
        node_tag[be[tag == k]] = k
    return Mesh(p, t, be, tag, node_tag)


def true_area(plate):
    """Plate minus holes (circle plus the slot's straight part)."""
    return LX * LY - sum(np.pi * r ** 2 + 2 * r * np.linalg.norm(np.subtract(b, a))
                         for a, b, r in plate.holes)


if __name__ == "__main__":
    import os
    import time
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs("figures", exist_ok=True)
    rng = np.random.default_rng(3)
    cases = [("circle", 1), ("circle", 3), ("slot", 2)]
    colors = {HEATED: "#d1495b", WALL: "#4a4a4a", HOLE: "#1f77b4"}
    names = {HEATED: "heated edge", WALL: "insulated", HOLE: "cooling channel"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.4), layout="constrained")
    for ax, (kind, n) in zip(axes, cases):
        plate = random_plate(rng, kind, n)
        t0 = time.time()
        m = make_mesh(plate)
        q = quality(m.nodes, m.tris)
        err = abs(signed_area(m.nodes, m.tris).sum() / true_area(plate) - 1)
        print(f"{n} {kind}(s): {len(m.nodes)} nodes, {len(m.tris)} triangles, "
              f"quality min {q.min():.2f} mean {q.mean():.2f}, "
              f"area error {100 * err:.2f}%, {time.time() - t0:.1f} s")
        ax.triplot(*m.nodes.T, m.tris, color="#b8b8b8", lw=0.5)
        for k in colors:
            for i, e in enumerate(m.bedges[m.bedge_tag == k]):
                ax.plot(*m.nodes[e].T, color=colors[k], lw=2, label=names[k] if i == 0 else None)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{n} {kind}{'s' if n > 1 else ''}: {len(m.nodes)} nodes")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig("figures/mesh.png", dpi=150)