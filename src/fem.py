"""
Finite element solver for nonlinear, transient heat flow.

    d(theta)/dt = div( k(theta) grad(theta) ),     k(theta) = 1 + beta * theta
    left edge:   theta = g(t)                      the heating curve
    channels:    -k grad(theta).n = Bi * theta     cooling
    other edges: insulated
    start:       theta = 0

Discretised:  M dtheta/dt + (K(theta) + Bi R) theta = 0

"""
from laptop import limit_threads
limit_threads(1)

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from mesh import HEATED, HOLE, signed_area

T_END = 0.3
N_FRAMES = 30                          # learning steps
DT_FRAME = T_END / N_FRAMES            # 0.01


# ----------------------------------------------------------- heating curve
def smoothstep(s):
    s = np.clip(s, 0, 1)
    return s * s * (3 - 2 * s)


def random_heating(rng):
    """Warm up to one level, then move smoothly to a second one.

    Returned as values at the 31 frame times, linear in between.
    """
    level1, level2 = rng.uniform(0.5, 1.0, 2)
    warm_up = rng.uniform(0.03, 0.10)
    change_at, change_time = rng.uniform(0.12, 0.20), rng.uniform(0.03, 0.08)
    t = np.linspace(0, T_END, N_FRAMES + 1)
    return level1 * smoothstep(t / warm_up) + \
        (level2 - level1) * smoothstep((t - change_at) / change_time)


# ---------------------------------------------------------------- matrices
class HeatFEM:
    """Builds everything that depends only on the mesh, once."""

    def __init__(self, mesh):
        self.mesh = mesh
        p, t, n = mesh.nodes, mesh.tris, len(mesh.nodes)
        self.n = n
        self.hot = mesh.node_tag == HEATED
        area = signed_area(p, t)

        # Gradient of phi_i: opposite edge rotated by 90 degrees / (2 area)
        opposite = p[t[:, [2, 0, 1]]] - p[t[:, [1, 2, 0]]]
        grad = np.stack([-opposite[..., 1], opposite[..., 0]], axis=-1)
        grad /= 2 * area[:, None, None]
        K_local = area[:, None, None] * (grad @ grad.transpose(0, 2, 1))
        M_local = area[:, None, None] / 12 * (np.ones((3, 3)) + np.eye(3))

        e = mesh.bedges[mesh.bedge_tag == HOLE]
        length = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)
        R_local = length[:, None, None] / 6 * (np.ones((2, 2)) + np.eye(2))

        # All matrices share the pattern of M: one slot per connected node pair.
        rows, cols = np.repeat(t, 3, axis=1).ravel(), np.tile(t, (1, 3)).ravel()
        code = rows.astype(np.int64) * n + cols
        pairs, slot = np.unique(code, return_inverse=True)
        self.row, self.col = pairs // n, pairs % n
        n_slots, n_tris = len(pairs), len(t)

        self.M = np.bincount(slot, M_local.ravel(), n_slots)
        # Assembly as a matrix: K values = assemble_K @ (k of every triangle)
        self.assemble_K = sp.csr_matrix(
            (K_local.ravel(), (slot, np.repeat(np.arange(n_tris), 9))), (n_slots, n_tris))
        r_code = np.repeat(e, 2, axis=1).ravel().astype(np.int64) * n + np.tile(e, (1, 2)).ravel()
        self.R = np.bincount(np.searchsorted(pairs, r_code), R_local.ravel(), n_slots)

    def matrix(self, values):
        return sp.csr_matrix((values, (self.row, self.col)), (self.n, self.n))

    def K(self, theta, beta):
        """Stiffness with k(theta) at the centre of every triangle."""
        k = 1 + beta * theta[self.mesh.tris].mean(axis=1)
        return self.assemble_K @ k

    def solve(self, Bi, beta, heating, substeps=4, dt_frame=DT_FRAME, tol=1e-6):
        """Backward Euler in time, Picard iteration for the nonlinearity.

        heating: edge temperature at frames 0..F. Returns theta (F + 1, N).
        """
        dt = dt_frame / substeps
        M, hot, free = self.matrix(self.M), self.hot, ~self.hot
        theta = np.zeros(self.n)
        theta[hot] = heating[0]
        frames, self.picard = [theta], 0
        for f in range(1, len(heating)):
            for s in range(1, substeps + 1):
                rhs = (M @ theta)[free]
                new = theta.copy()
                new[hot] = heating[f - 1] + (heating[f] - heating[f - 1]) * s / substeps
                for _ in range(50):
                    A = self.matrix(self.M + dt * (self.K(new, beta) + Bi * self.R))[free]
                    x = splu(A[:, free].tocsc()).solve(rhs - A[:, hot] @ new[hot])
                    change = np.abs(x - new[free]).max()
                    new[free] = x
                    self.picard += 1
                    if beta == 0 or change < tol:
                        break
                else:
                    raise RuntimeError("Picard iteration did not converge")
                theta = new
            frames.append(theta)
        return np.array(frames)


# --------------------------------------------------------- exact solutions
def slab_exact(x, t, terms=200):
    """No channels, beta = 0, edge switched on at once: Fourier series."""
    k = (2 * np.arange(terms) + 1) * np.pi / 2
    return 1 - np.sum(2 / k * np.sin(np.outer(x, k)) * np.exp(-k ** 2 * t), axis=1)


def steady_exact(x, Bi, beta):
    """Left edge at 1, right edge cooled, nonlinear conductivity (THEORY.md, 5)."""
    # beta/2 * T^2 + (1 + Bi) * T - (1 + beta/2) = 0 at the right edge
    a, b, c = beta / 2, 1 + Bi, -(1 + beta / 2)
    right = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
    F = 1 + beta / 2 - Bi * right * x                 # F = T + beta/2 T^2 is linear in x
    return (-1 + np.sqrt(1 + 2 * beta * F)) / beta


if __name__ == "__main__":
    import os
    import time
    from dataclasses import replace
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mesh import LX, Mesh, Plate, make_mesh, random_plate

    rel = lambda a, b: 100 * np.linalg.norm(a - b) / np.linalg.norm(b)

    # Check 1: the triangle calculated by hand in THEORY.md
    tri = Mesh(np.array([[0, 0], [1, 0], [0, 1.0]]), np.array([[0, 1, 2]]),
               np.zeros((0, 2), int), np.zeros(0, int), np.zeros(3, int))
    fem = HeatFEM(tri)
    assert np.allclose(fem.matrix(fem.K(np.zeros(3), 0)).toarray(),
                       [[1, -.5, -.5], [-.5, .5, 0], [-.5, 0, .5]])
    assert np.allclose(fem.matrix(fem.M).toarray() * 24, [[2, 1, 1], [1, 2, 1], [1, 1, 2]])
    print("1. hand-calculated triangle: OK")

    # Check 2: time-dependent, linear
    plain = make_mesh(Plate([]))
    theta = HeatFEM(plain).solve(Bi=0, beta=0, heating=np.ones(N_FRAMES + 1))
    for f in (5, 30):
        err = rel(theta[f], slab_exact(plain.nodes[:, 0], f * DT_FRAME))
        print(f"2. linear, exact series, t = {f * DT_FRAME:.2f}: error {err:.2f}%")
        assert err < 2

    # Check 3: nonlinear with cooling on the right edge, long time
    tag = plain.bedge_tag.copy()
    tag[np.abs(plain.nodes[plain.bedges].mean(axis=1)[:, 0] - LX) < 1e-6] = HOLE
    theta = HeatFEM(replace(plain, bedge_tag=tag)).solve(
        Bi=5, beta=1.5, heating=np.ones(41), substeps=1, dt_frame=0.5)
    err = rel(theta[-1], steady_exact(plain.nodes[:, 0], 5, 1.5))
    print(f"3. nonlinear, exact steady state: error {err:.4f}%")
    assert err < 0.1

    # Check 4: is our coarse mesh and time step good enough for the dataset?
    c1, c2 = np.array([0.35, 0.3]), np.array([0.7, 0.2])
    plate = Plate([(c1, c1, 0.07), (c2, c2, 0.08)])
    heating = random_heating(np.random.default_rng(0))
    from scipy.interpolate import LinearNDInterpolator
    fine = make_mesh(plate, 0.0125, 0.025)
    reference = HeatFEM(fine).solve(10, 1.0, heating, substeps=16)
    mesh = make_mesh(plate)
    coarse = HeatFEM(mesh).solve(10, 1.0, heating)
    inside = mesh.node_tag != HOLE                    # curved walls differ slightly
    at = LinearNDInterpolator(fine.nodes, reference.T)(mesh.nodes[inside]).T
    err = rel(coarse[:, inside], at)
    print(f"4. dataset resolution ({len(mesh.nodes)} nodes) against {len(fine.nodes)} nodes "
          f"and 4x smaller steps: difference {err:.2f}%")
    assert err < 2

    # Figure
    os.makedirs("figures", exist_ok=True)
    rng = np.random.default_rng(4)
    mesh = make_mesh(random_plate(rng, "circle", 3))
    fem, heating = HeatFEM(mesh), random_heating(rng)
    fig, axes = plt.subplots(2, 4, figsize=(15, 4.6), layout="constrained")
    t = np.linspace(0, T_END, N_FRAMES + 1)
    for row, (Bi, beta) in zip(axes, ((2, 0.0), (30, 1.5))):
        start = time.time()
        theta = fem.solve(Bi, beta, heating)
        print(f"Bi = {Bi}, beta = {beta}: {time.time() - start:.2f} s, "
              f"range {theta.min():.4f} to {theta.max():.3f}")
        row[0].plot(t, heating, color="#d1495b")
        row[0].set(xlabel="time", ylabel="edge temperature", ylim=(0, 1.05),
                   title=f"heating curve (Bi = {Bi}, beta = {beta})")
        for ax, f in zip(row[1:], (5, 12, 30)):
            im = ax.tricontourf(*mesh.nodes.T, mesh.tris, np.clip(theta[f], 0, 1),
                                levels=np.linspace(0, 1, 21), cmap="inferno")
            ax.set(aspect="equal", title=f"t = {f * DT_FRAME:.2f}")
            ax.axis("off")
    fig.colorbar(im, ax=axes, label="temperature", shrink=0.8)
    fig.savefig("figures/fem.png", dpi=130)