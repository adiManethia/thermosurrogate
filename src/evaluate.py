
from laptop import limit_threads
limit_threads(2)

import json
import os
import time

import numpy as np

from dataset import average_profile, load, profile_error
from fem import DT_FRAME, HeatFEM
from mesh import HEATED, HOLE, WALL, Mesh, unique_edges

NAMES = {
    "gnn_160_phys": "GNN + physics, 160 plates",
    "gnn_160": "GNN, 160 plates",
    "gnn_20_phys": "GNN + physics, 20 plates",
    "gnn_20": "GNN, 20 plates",
    "deeponet_160": "DeepONet, 160 plates",
    "nomsg_160": "GNN without messages",
}
SPLITS = {"test": "new layouts", "slots": "new kind of shape"}


def rel_error(guess, truth):
    """Relative L2 error in percent over all nodes and times."""
    return 100 * np.linalg.norm(guess - truth) / np.linalg.norm(truth)


def rebuild_mesh(s):
    """The dataset stores nodes and triangles; FEM also needs the tagged edges."""
    edges, count = unique_edges(s["tris"])
    edges = edges[count == 1]
    node_tag = s["node_tag"]
    mid = s["nodes"][edges].mean(axis=1)
    tag = np.full(len(edges), WALL)
    tag[(node_tag[edges] == HOLE).all(axis=1)] = HOLE
    tag[mid[:, 0] < 1e-6] = HEATED
    return Mesh(s["nodes"].astype(float), s["tris"], edges, tag, node_tag)


# --------------------------------------------------- everything with PyTorch
def predict_all(sims):
    """predictions[split][name][seed] = list of (N, 31) arrays, one per plate."""
    import torch
    from models import collate, to_graph
    from train import RUNS, load_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {split: {} for split in sims}
    for split in sims:
        g = collate([to_graph(s, device) for s in sims[split]])
        ends = np.cumsum([len(s["nodes"]) for s in sims[split]])[:-1]
        for name, (_, _, _, seeds) in RUNS.items():
            out[split][name] = [np.split(load_model(name, seed, device).rollout(g).cpu().numpy(), ends)
                                for seed in range(seeds)]
    return out


def time_models(sims):
    """Milliseconds per plate, one plate at a time, including data transfer."""
    import torch
    from models import collate, to_graph
    from train import load_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {}
    for name in ("gnn_160_phys", "deeponet_160"):
        model, times = load_model(name, 0, device), []
        for i, s in enumerate([sims[0]] * 3 + sims):            # the first 3 only warm up
            start = time.perf_counter()
            model.rollout(collate([to_graph(s, device)])).cpu()
            if i >= 3:
                times.append(1000 * (time.perf_counter() - start))
        out[name] = float(np.median(times))
        # All plates together: a GPU is made for this
        start = time.perf_counter()
        model.rollout(collate([to_graph(s, device) for s in sims])).cpu()
        out[name + "_batch"] = 1000 * (time.perf_counter() - start) / len(sims)
    return out


def time_fem(sims):
    """FEM at the dataset setting, and as fast as it can be with similar accuracy."""
    out = {}
    for name, substeps, tol in (("fem", 4, 1e-6), ("fem_fast", 1, 1e-3)):
        times, errors = [], []
        for s in sims:
            mesh = rebuild_mesh(s)
            start = time.perf_counter()
            theta = HeatFEM(mesh).solve(float(s["Bi"][0]), float(s["beta"][0]),
                                        s["heating"][0].astype(float), substeps=substeps, tol=tol)
            times.append(1000 * (time.perf_counter() - start))
            errors.append(rel_error(theta.T, s["theta"]))
        out[name], out[name + "_error"] = float(np.median(times)), float(np.mean(errors))
    return out


# ------------------------------------------------------------------- report
def summarise(sims, predictions, profile):
    summary = {}
    for split in SPLITS:
        rows = {"average_profile": dict(
            mean=float(np.mean([profile_error(profile, s) for s in sims[split]])))}
        for name, seeds in predictions[split].items():
            e = np.array([[rel_error(p, s["theta"]) for p, s in zip(run, sims[split])]
                          for run in seeds])                           # (seeds, plates)
            per_seed = e.mean(axis=1)
            rows[name] = dict(mean=float(per_seed.mean()), low=float(per_seed.min()),
                              high=float(per_seed.max()), worst_plate=float(e.mean(axis=0).max()),
                              per_plate=e.mean(axis=0).tolist())
        for n in (160, 20):                       # on how many plates does physics win?
            a, b = (np.array(rows[k]["per_plate"]) for k in (f"gnn_{n}_phys", f"gnn_{n}"))
            rows[f"physics_wins_{n}"] = int((a < b).sum())
        summary[split] = rows
    return summary


def write_table(summary, speed, path="results/table.md"):
    lines = ["| Model | New layouts (test) | New kind of shape (slots) |", "|---|---|---|"]
    for name, label in NAMES.items():
        cells = []
        for split in SPLITS:
            r = summary[split][name]
            cells.append(f"{r['mean']:.1f}% ({r['low']:.1f} to {r['high']:.1f})"
                         if r["high"] > r["low"] else f"{r['mean']:.1f}%")
        lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
    base = [summary[s]["average_profile"]["mean"] for s in SPLITS]
    lines += [f"| Average training temperature | {base[0]:.1f}% | {base[1]:.1f}% |", "",
              "| Method | Time per plate | Error |", "|---|---|---|",
              f"| FEM, dataset setting | {speed['fem']:.0f} ms | reference |",
              f"| FEM, large steps | {speed['fem_fast']:.0f} ms | {speed['fem_fast_error']:.1f}% |"]
    for name, label in (("gnn_160_phys", "GNN + physics"), ("deeponet_160", "DeepONet")):
        lines += [f"| {label}, one plate | {speed[name]:.0f} ms | {summary['test'][name]['mean']:.1f}% |",
                  f"| {label}, 20 plates at once | {speed[name + '_batch']:.1f} ms | "
                  f"{summary['test'][name]['mean']:.1f}% |"]
    text = "\n".join(lines) + "\n"
    with open(path, "w") as f:
        f.write(text)
    return text


# ------------------------------------------------------------------ figures
BLUE, ORANGE, GREY = "#2a6fbb", "#d9822b", "#777777"


def plot_comparison(plt, summary):
    fig, ax = plt.subplots(figsize=(8.5, 4), layout="constrained")
    names = list(NAMES)
    for split, color, shift in (("test", BLUE, -0.13), ("slots", ORANGE, 0.13)):
        r = [summary[split][n] for n in names]
        y = np.arange(len(names)) + shift
        mean = np.array([q["mean"] for q in r])
        spread = [mean - [q["low"] for q in r], np.array([q["high"] for q in r]) - mean]
        ax.errorbar(mean, y, xerr=spread, fmt="o", color=color, capsize=3,
                    label=f"{split} ({SPLITS[split]})")
        for m, q, yy in zip(mean, r, y):
            ax.annotate(f"{m:.1f}%", (q["high"], yy), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8, color=color)
    base = summary["test"]["average_profile"]["mean"]
    ax.axvline(base, color=GREY, ls="--", lw=1)
    ax.annotate("simple average", (base, 1.0), xycoords=("data", "axes fraction"),
                xytext=(-4, -4), textcoords="offset points", ha="right", va="top",
                fontsize=8, color=GREY)
    ax.set_yticks(range(len(names)), [NAMES[n] for n in names])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(right=130)
    ticks = [2, 5, 10, 20, 50, 100]
    ax.set_xticks(ticks, [f"{t}%" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("relative error over the whole simulation (log scale); bars: lowest and highest seed")
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    fig.savefig("figures/comparison.png", dpi=150)


def plot_over_time(plt, sims, predictions):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True, layout="constrained")
    for ax, split in zip(axes, SPLITS):
        truth = np.concatenate([s["theta"] for s in sims[split]])
        t = np.arange(truth.shape[1]) * DT_FRAME
        for name, color in (("gnn_160_phys", BLUE), ("deeponet_160", ORANGE)):
            curves = np.array([np.sqrt(((np.concatenate(run) - truth) ** 2).mean(axis=0))
                               for run in predictions[split][name]])
            ax.plot(t, curves.mean(axis=0), color=color, label=NAMES[name])
            ax.fill_between(t, curves.min(axis=0), curves.max(axis=0), color=color, alpha=0.2, lw=0)
        ax.set(title=f"{split}: {SPLITS[split]}", xlabel="time")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("typical error (temperature)")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=False)
    fig.savefig("figures/over_time.png", dpi=150)


def plot_examples(plt, sims, predictions, summary):
    """The plate with the MEDIAN error, so the figure is not a lucky pick."""
    fig, axes = plt.subplots(2, 5, figsize=(17, 4), layout="constrained")
    rows = []
    for split in SPLITS:
        order = np.argsort(summary[split]["gnn_160_phys"]["per_plate"])
        i = int(order[len(order) // 2])
        s = sims[split][i]
        rows.append((split, s, predictions[split]["gnn_160_phys"][0][i][:, -1],
                     predictions[split]["deeponet_160"][0][i][:, -1]))
    top = max(np.abs(p - s["theta"][:, -1]).max() for _, s, a, b in rows for p in (a, b))
    for row, (split, s, gnn, deep) in zip(axes, rows):
        truth = s["theta"][:, -1]
        panels = [(f"{split}: FEM", truth, 0), ("GNN + physics", gnn, 0),
                  ("GNN error", np.abs(gnn - truth), 1), ("DeepONet", deep, 0),
                  ("DeepONet error", np.abs(deep - truth), 1)]
        for ax, (title, v, is_error) in zip(row, panels):
            levels = np.linspace(0, top if is_error else 1, 21)
            im = ax.tricontourf(*s["nodes"].T, s["tris"], np.clip(v, 0, levels[-1]), levels=levels,
                                cmap="viridis" if is_error else "inferno")
            if is_error:
                im_error = im
            else:
                im_theta = im
            ax.set(aspect="equal", title=title)
            ax.axis("off")
    fig.colorbar(im_theta, ax=axes[0], label="temperature, t = 0.3", ticks=[0, 0.25, 0.5, 0.75, 1])
    fig.colorbar(im_error, ax=axes[1], label="error", format="%.2f")
    fig.savefig("figures/examples.png", dpi=130)


def report(sims, predictions, speed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    summary = summarise(sims, predictions, average_profile(load("train")))
    print("\n" + write_table(summary, speed))
    for split in SPLITS:
        r, n = summary[split], len(sims[split])
        print(f"{split}: physics is better on {r['physics_wins_160']}/{n} plates (160 training "
              f"plates) and {r['physics_wins_20']}/{n} (20); worst plate for the best GNN "
              f"{r['gnn_160_phys']['worst_plate']:.1f}%")
    if os.path.exists("results/pinn.json"):
        with open("results/pinn.json") as f:
            pinn = json.load(f)
        print(f"PINN, its own single plate: {pinn['error']:.2f}% after {pinn['minutes']:.1f} min of training")
    with open("results/summary.json", "w") as f:
        json.dump(dict(errors=summary, speed_ms=speed), f, indent=1)
    plot_comparison(plt, summary)
    plot_over_time(plt, sims, predictions)
    plot_examples(plt, sims, predictions, summary)
    print("figures: comparison.png, over_time.png, examples.png")


if __name__ == "__main__":
    sims = {split: load(split) for split in SPLITS}
    print("predicting ...", flush=True)
    predictions = predict_all(sims)
    print("timing ...", flush=True)
    speed = time_models(sims["test"])
    speed.update(time_fem(sims["test"]))
    report(sims, predictions, speed)