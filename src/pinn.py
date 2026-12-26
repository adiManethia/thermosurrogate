"""
Physics-informed neural network: learns ONE plate from the equation alone.

It never sees a FEM temperature. FEM is only used at the end to check it.

"""
from laptop import CoolGuard, limit_threads
limit_threads(2)

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from fem import DT_FRAME, HeatFEM, N_FRAMES, T_END, smoothstep
from mesh import LX, LY, Plate, make_mesh

# The one plate: two round channels, fixed settings, one smooth warm-up
CHANNELS = [(0.35, 0.32, 0.08), (0.65, 0.18, 0.07)]      # centre x, centre y, radius
BI, BETA = 5.0, 1.0
LEVEL, WARM_UP = 0.9, 0.15

STEPS, LR = 10000, 3e-3
N_INSIDE, N_CHANNEL, N_WALL = 1500, 300, 300
BOUNDARY_WEIGHT = 300.0
torch.set_default_dtype(torch.float64)                   # second derivatives need precision


def heating(t):
    s = torch.clamp(t / WARM_UP, 0, 1)
    return LEVEL * s * s * (3 - 2 * s)


class PINN(nn.Module):
    def __init__(self, dim=48, depth=4):
        super().__init__()
        sizes = [3] + [dim] * depth + [1]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
        for layer in self.layers:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, y, t):
        h = torch.stack([2 * x / LX - 1, 2 * y / LY - 1, 2 * t / T_END - 1], dim=1)
        for layer in self.layers[:-1]:
            h = torch.tanh(layer(h))
        n = self.layers[-1](h)[:, 0]
        # Built in: theta = heating(t) at x = 0, and theta = 0 at t = 0
        return heating(t) * (1 - x) ** 2 + x * (t / T_END) * n


def d(f, *inputs):
    """Derivatives of f with respect to the inputs, by automatic differentiation."""
    return torch.autograd.grad(f.sum(), inputs, create_graph=True)


# ----------------------------------------------------------------- points
def points_inside(n, device):
    """Random places in the material (not in a channel) and random times."""
    x, y = torch.rand(4 * n, device=device) * LX, torch.rand(4 * n, device=device) * LY
    keep = torch.ones_like(x, dtype=torch.bool)
    for cx, cy, r in CHANNELS:
        keep &= (x - cx) ** 2 + (y - cy) ** 2 > r ** 2
    return x[keep][:n], y[keep][:n], torch.rand(n, device=device) * T_END


def points_on_boundary(device):
    """Points, outward directions and cooling strength (Bi or 0)."""
    c = torch.tensor(CHANNELS, device=device)
    c = c[torch.randint(0, len(CHANNELS), (N_CHANNEL,), device=device)]
    angle = torch.rand(N_CHANNEL, device=device) * 2 * torch.pi
    nx, ny = torch.cos(angle), torch.sin(angle)
    x1, y1 = c[:, 0] + c[:, 2] * nx, c[:, 1] + c[:, 2] * ny    # exact circle, no mesh

    # Insulated walls: top, bottom, right, chosen by their length
    side = torch.multinomial(torch.tensor([LX, LX, LY], device=device), N_WALL, replacement=True)
    u = torch.rand(N_WALL, device=device)
    zero, one = torch.zeros_like(u), torch.ones_like(u)
    x2 = torch.where(side == 2, LX * one, LX * u)
    y2 = torch.where(side == 0, LY * one, torch.where(side == 1, zero, LY * u))
    nx2 = torch.where(side == 2, one, zero)
    ny2 = torch.where(side == 0, one, torch.where(side == 1, -one, zero))

    # Out of the material means INTO the channel, hence the minus signs.
    return (torch.cat([x1, x2]), torch.cat([y1, y2]),
            torch.rand(N_CHANNEL + N_WALL, device=device) * T_END,
            torch.cat([-nx, nx2]), torch.cat([-ny, ny2]),
            torch.cat([torch.full_like(nx, BI), zero]))


# ----------------------------------------------------------------- losses
def equation_loss(model, device):
    """d(theta)/dt = k (theta_xx + theta_yy) + beta (theta_x^2 + theta_y^2)"""
    x, y, t = (p.requires_grad_(True) for p in points_inside(N_INSIDE, device))
    theta = model(x, y, t)
    tx, ty, tt = d(theta, x, y, t)
    txx, tyy = d(tx, x)[0], d(ty, y)[0]
    r = tt - (1 + BETA * theta) * (txx + tyy) - BETA * (tx ** 2 + ty ** 2)
    return r.square().mean()


def boundary_loss(model, device):
    """k * (slope out of the material) + Bi * theta = 0"""
    x, y, t, nx, ny, bi = points_on_boundary(device)
    x.requires_grad_(True)
    y.requires_grad_(True)
    theta = model(x, y, t)
    tx, ty = d(theta, x, y)
    r = (1 + BETA * theta) * (tx * nx + ty * ny) + bi * theta
    return (r.square() / (1 + bi)).mean()


@torch.no_grad()
def predict(model, nodes, device):
    """Temperature at the mesh nodes for all 31 frames, shape (N, 31)."""
    x, y = torch.as_tensor(nodes, dtype=torch.float64, device=device).T
    return torch.stack([model(x, y, torch.full_like(x, f * DT_FRAME))
                        for f in range(N_FRAMES + 1)], dim=1).cpu().numpy()


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = "cuda" if torch.cuda.is_available() else "cpu"
    plate = Plate([(np.array([cx, cy]), np.array([cx, cy]), r) for cx, cy, r in CHANNELS])
    mesh = make_mesh(plate)
    curve = LEVEL * smoothstep(np.arange(N_FRAMES + 1) * DT_FRAME / WARM_UP)
    truth = HeatFEM(mesh).solve(BI, BETA, curve).T
    rel = lambda p: 100 * np.linalg.norm(p - truth) / np.linalg.norm(truth)

    torch.manual_seed(0)
    model = PINN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1, (i + 1) / 200) * 0.5 * (1 + np.cos(np.pi * i / STEPS)))
    print(f"PINN on one plate, Bi = {BI}, beta = {BETA}, no training data")
    guard, start, history = CoolGuard(), time.time(), []
    for step in range(1, STEPS + 1):
        eq, bc = equation_loss(model, device), boundary_loss(model, device)
        loss = eq + BOUNDARY_WEIGHT * bc
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        guard.rest()
        if step % (STEPS // 10) == 0:
            err = rel(predict(model, mesh.nodes, device))      # only reported, never trained on
            history.append(dict(step=step, equation=eq.item(), boundary=bc.item(), error=err))
            print(f"  step {step:6d}  equation {eq.item():.4f}  boundary {bc.item():.5f}  "
                  f"error against FEM {err:6.2f}%  {(time.time() - start) / 60:.1f} min", flush=True)

    minutes = (time.time() - start) / 60
    os.makedirs("results/weights", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    torch.save(model.state_dict(), "results/weights/pinn.pt")
    with open("results/pinn.json", "w") as f:
        json.dump(dict(error=history[-1]["error"], minutes=minutes, Bi=BI, beta=BETA,
                       history=history), f, indent=1)

    guess = predict(model, mesh.nodes, device)
    fig, axes = plt.subplots(2, 3, figsize=(13, 4.8), layout="constrained")
    wrong = np.abs(guess - truth)
    for row, f in zip(axes, (10, 30)):
        for ax, values, name in zip(row, (truth, guess), ("FEM", "PINN")):
            im = ax.tricontourf(*mesh.nodes.T, mesh.tris, np.clip(values[:, f], 0, 1),
                                levels=np.linspace(0, 1, 21), cmap="inferno")
            ax.set_title(f"{name}, t = {f * DT_FRAME:.1f}")
        im2 = row[2].tricontourf(*mesh.nodes.T, mesh.tris, wrong[:, f],
                                 levels=np.linspace(0, max(wrong.max(), 1e-6), 21), cmap="viridis")
        row[2].set_title(f"absolute error, t = {f * DT_FRAME:.1f}")
        for ax in row:
            ax.set_aspect("equal")
            ax.axis("off")
    fig.colorbar(im, ax=axes[:, :2], label="temperature", shrink=0.8)
    fig.colorbar(im2, ax=axes[:, 2], label="error", shrink=0.8)
    fig.savefig("figures/pinn.png", dpi=130)
    print(f"final error {history[-1]['error']:.2f}%, figure saved to figures/pinn.png")