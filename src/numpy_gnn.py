"""
The trained GNN in plain NumPy, for the website. Same maths as HeatGNN in models.py.

PyTorch is needed for training (gradients, GPU). For predictions, a GNN is only
matrix products, sums and one activation function.
"""
import numpy as np
import scipy.sparse as sp

from mesh import HEATED

EDGE_SCALE, DIFF_SCALE = 0.045, 0.05            # must equal the values in models.py


def silu(x):
    return x / (1 + np.exp(-np.clip(x, -60, 60)))


class NumpyGNN:
    def __init__(self, path):
        with np.load(path) as f:
            self.w = {k: f[k] for k in f.files}
        self.n_layers = 1 + max(int(k.split(".")[1]) for k in self.w if k.startswith("layers."))

    def linear(self, name, x):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def mlp(self, name, x):
        """Two linear layers with SiLU between them (positions 0 and 2 in PyTorch)."""
        return self.linear(name + ".2", silu(self.linear(name + ".0", x)))

    def norm(self, name, x):
        centred = x - x.mean(axis=1, keepdims=True)
        std = np.sqrt((centred ** 2).mean(axis=1, keepdims=True) + 1e-5)
        return centred / std * self.w[name + ".weight"] + self.w[name + ".bias"]

    def rollout(self, s):
        """s: one simulation as a dict (see dataset.py). Returns (N, 31)."""
        n, f32 = len(s["nodes"]), np.float32
        edge = s["row"] != s["col"]
        dst, src = s["row"][edge], s["col"][edge]
        rel = (s["nodes"][src] - s["nodes"][dst]) / EDGE_SCALE
        edge_static = np.column_stack([rel, np.linalg.norm(rel, axis=1)]).astype(f32)
        static = np.column_stack([
            np.eye(4)[s["node_tag"]], s["hole_dist"],
            np.full(n, np.log10(s["Bi"][0])), np.full(n, s["beta"][0])]).astype(f32)
        # "Add up all messages arriving at a node" is a sparse matrix product.
        gather = sp.csr_matrix((np.ones(len(dst), f32), (dst, np.arange(len(dst)))), (n, len(dst)))

        hot, heating = s["node_tag"] == HEATED, s["heating"][0]
        theta = np.where(hot, heating[0], 0).astype(f32)
        frames = [theta]
        for g in heating[1:]:
            theta = np.where(hot, g, theta).astype(f32)
            diff = (theta[src] - theta[dst]) / DIFF_SCALE
            h = self.mlp("node_encoder", np.column_stack([theta, static]))
            e = self.mlp("edge_encoder", np.column_stack([edge_static, diff]))
            for i in range(self.n_layers):
                message = self.mlp(f"layers.{i}.edge_mlp", np.concatenate([h[dst], h[src], e], axis=1))
                update = self.mlp(f"layers.{i}.node_mlp", np.concatenate([h, gather @ message], axis=1))
                h = h + self.norm(f"layers.{i}.norm", update)
            change = self.w["change_scale"] * self.mlp("decoder", h)[:, 0]
            theta = np.where(hot, theta, theta + change).astype(f32)
            frames.append(theta)
        return np.array(frames).T
