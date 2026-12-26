"""
Physics loss: how badly does a prediction break the heat equation?

One backward Euler step of the FEM equation, moved to one side:

    r = M (new - old) + dt (K(new) + Bi R) new

r = 0 means the prediction obeys the equation. Everything is differentiable,
so the GNN can be trained to make r small.

"""
from laptop import limit_threads
limit_threads(2)

import torch

from fem import DT_FRAME


def _add_up(values, index, n):
    return torch.zeros(n, device=values.device).index_add(0, index, values)


def residual(g, old, new):
    """Residual at every free node, in units of temperature."""
    n, tris, dt = g["n"], g["tris"], DT_FRAME
    Bi, beta = 10 ** g["settings"][:, 0], g["settings"][:, 1]
    beta_tri = beta[g["plate"][tris[:, 0]]]

    # Gradients of the three shape functions in every triangle, as in fem.py
    p = g["pos"][tris]                                              # (T, 3, 2)
    opposite = p[:, [2, 0, 1]] - p[:, [1, 2, 0]]
    d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    area = 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    grad = torch.stack([-opposite[..., 1], opposite[..., 0]], dim=-1) / (2 * area)[:, None, None]

    # K(new) @ new, one triangle at a time: area * k * grad_i . grad(theta)
    k = 1 + beta_tri * new[tris].mean(dim=1)
    grad_theta = (grad * new[tris][..., None]).sum(dim=1)           # (T, 2)
    heat = (area * k)[:, None] * (grad * grad_theta[:, None]).sum(dim=2)
    conduction = _add_up(heat.ravel(), tris.ravel(), n)

    row, col = g["row"], g["col"]
    storage = _add_up(g["M"] * (new - old)[col], row, n)
    R = g["R"] * Bi[g["plate"][row]]
    cooling = _add_up(R * new[col], row, n)
    r = storage + dt * (conduction + cooling)

    # Divide by the matrix diagonal, so small and large triangles count alike.
    k_diag = (area * (1 + 0.4 * beta_tri))[:, None] * grad.square().sum(dim=2)
    diagonal = row == col
    scale = _add_up((g["M"] + dt * R)[diagonal], row[diagonal], n) \
        + dt * _add_up(k_diag.ravel(), tris.ravel(), n)
    return (r / scale)[~g["hot"]]


if __name__ == "__main__":
    from dataset import load
    from models import collate, to_graph, typical_change

    graphs = [to_graph(s) for s in load("train")[:20]]
    g, unit = collate(graphs), typical_change(graphs)
    good = bad = 0
    for f in range(30):
        old, new = g["theta"][:, f], g["theta"][:, f + 1]
        frozen = torch.where(g["hot"], new, old)              # only the edge changes
        good += (residual(g, old, new) / unit).square().mean().item() / 30
        bad += (residual(g, old, frozen) / unit).square().mean().item() / 30
    print(f"mean squared residual: true data {good:.6f}, 'nothing changes' {bad:.4f}")
    assert good < 0.01 * bad

    guess = g["theta"][:, 11].clone().requires_grad_(True)
    residual(g, g["theta"][:, 10], guess).square().mean().backward()
    assert torch.isfinite(guess.grad).all() and guess.grad.abs().sum() > 0
    print("gradients: OK")