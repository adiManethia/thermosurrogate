"""
Trains the models, with cooling breaks.


"""
from laptop import CoolGuard, cpu_temp, gpu_temp, limit_threads
limit_threads(2)

import argparse
import json
import os
import time

import numpy as np
import torch

from dataset import load
from fem import DT_FRAME, N_FRAMES
from models import DeepONet, HeatGNN, collate, to_graph, typical_change
from physics import residual

# name: (model, training plates, physics weight, seeds)
RUNS = {
    "gnn_160":      ("gnn", 160, 0.0, 3),
    "gnn_160_phys": ("gnn", 160, 3.0, 3),
    "gnn_20":       ("gnn", 20, 0.0, 3),
    "gnn_20_phys":  ("gnn", 20, 3.0, 3),
    "deeponet_160": ("deeponet", 160, 0.0, 3),
    "nomsg_160":    ("nomsg", 160, 0.0, 1),
}
NOISE = 0.003
WEIGHTS, LOGS = "results/weights", "results/runs"


def build(kind, change_scale=1.0):
    if kind == "deeponet":
        return DeepONet()
    return HeatGNN(change_scale=change_scale, messages=kind == "gnn")


def load_model(name, seed=0, device="cpu"):
    saved = torch.load(f"{WEIGHTS}/{name}_s{seed}.pt", map_location=device)
    model = build(saved["kind"]).to(device)
    model.load_state_dict(saved["state"])
    return model.eval()


def gnn_loss(model, g, physics_weight):
    """One time step per plate, at a random time."""
    device, plates = g["pos"].device, g["n_graphs"]
    k = torch.randint(0, N_FRAMES, (plates,), device=device)
    node, k_node = torch.arange(g["n"], device=device), k[g["plate"]]
    old, new = g["theta"][node, k_node], g["theta"][node, k_node + 1]
    edge = g["heating"][torch.arange(plates, device=device), k + 1]

    # Slightly wrong input, correct target: learn to repair small errors.
    pred = model(g, old + NOISE * torch.randn_like(old), edge)
    unit = model.change_scale
    loss = ((pred - new)[~g["hot"]] / unit).square().mean()
    if physics_weight:
        loss = loss + physics_weight * (residual(g, old, pred) / unit).square().mean()
    return loss


def deeponet_loss(model, g, points=8192):
    """Random places and times from all plates in the batch."""
    device = g["pos"].device
    i = torch.randint(0, g["n"], (points,), device=device)
    k = torch.randint(1, N_FRAMES + 1, (points,), device=device)
    xyt = torch.cat([g["pos"][i], k[:, None] * DT_FRAME], dim=1)
    return (model(g, xyt, g["plate"][i]) - g["theta"][i, k]).square().mean()


@torch.no_grad()
def rollout_errors(model, graphs):
    """Relative L2 error in percent over the whole simulation, one per plate."""
    g = collate(graphs)
    wrong = model.rollout(g) - g["theta"]
    per_plate = lambda x: torch.zeros(len(graphs), device=x.device).index_add(
        0, g["plate"], x.square().sum(dim=1))
    return (100 * (per_plate(wrong) / per_plate(g["theta"])).sqrt()).cpu().numpy()


def train(name, seed, steps, lr=1e-3):
    kind, n_train, physics_weight, _ = RUNS[name]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    graphs = [to_graph(s, device) for s in load("train")[:n_train]]
    val = [to_graph(s, device) for s in load("val")]
    batch = 16 if kind == "deeponet" else 8

    model = build(kind, typical_change(graphs)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # Short warm-up, then a slow decay to almost zero.
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    print(f"\n{name}, seed {seed}: {n_train} plates, physics weight {physics_weight}", flush=True)

    guard, start = CoolGuard(), time.time()
    best, history, total, every = float("inf"), [], 0.0, max(steps // 10, 1)
    for step in range(1, steps + 1):
        pick = rng.choice(n_train, batch, replace=False)
        g = collate([graphs[i] for i in pick])
        loss = deeponet_loss(model, g) if kind == "deeponet" else gnn_loss(model, g, physics_weight)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        total = total + loss.detach()
        guard.rest()

        if step % every == 0:
            error = float(rollout_errors(model, val).mean())
            history.append(dict(step=step, loss=float(total) / every, val_error=error))
            total, note = 0.0, ""
            if error < best:                     # keep the best full simulation
                best, note = error, "saved"
                os.makedirs(WEIGHTS, exist_ok=True)
                torch.save(dict(kind=kind, state=model.state_dict()), f"{WEIGHTS}/{name}_s{seed}.pt")
            print(f"  step {step:6d}  loss {history[-1]['loss']:.5f}  val error {error:6.2f}%  "
                  f"{(time.time() - start) / 60:4.1f} min  CPU {cpu_temp() or 0:.0f} C  "
                  f"GPU {gpu_temp() or 0:.0f} C  {note}", flush=True)
    if not np.isfinite(best):
        raise SystemExit("Training failed: the error was never a finite number.")
    os.makedirs(LOGS, exist_ok=True)
    with open(f"{LOGS}/{name}_s{seed}.json", "w") as f:
        json.dump(dict(name=name, seed=seed, n_train=n_train, physics_weight=physics_weight,
                       steps=steps, best_val_error=best, history=history), f, indent=1)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--only", choices=RUNS)
    a.add_argument("--all", action="store_true")
    a.add_argument("--steps", type=int, default=10000)
    a = a.parse_args()
    if a.all:
        jobs = [(name, seed) for seed in range(3) for name in RUNS if seed < RUNS[name][3]]
    elif a.only:
        jobs = [(a.only, 0)]
    else:
        raise SystemExit("Use --only gnn_160 for one model or --all for everything.")
    for name, seed in jobs:
        if os.path.exists(f"{LOGS}/{name}_s{seed}.json"):
            print(f"{name}, seed {seed}: already finished, skipping")
        else:
            train(name, seed, a.steps)