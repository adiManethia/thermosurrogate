"""
Creates and stores the simulations that all models learn from.

    train  160 plates with round channels
    val     20 plates with round channels
    test    20 plates with round channels   (new layouts and heating curves)
    slots   20 plates with slot channels    (a kind of shape never trained on)

Every simulation belongs to exactly one split.


"""
from laptop import CoolGuard, limit_threads
limit_threads(1)

import os

import numpy as np

from fem import DT_FRAME, HeatFEM, random_heating
from mesh import HEATED, LX, LY, make_mesh, quality, random_plate

SPLITS = {"train": (160, "circle"), "val": (20, "circle"),
          "test": (20, "circle"), "slots": (20, "slot")}
GRID = (32, 16)                  # fixed grid that describes any shape
DATA = "data"


def shape_on_grid(plate):
    """Distance to the nearest channel at 32 x 16 fixed points.

    Meshes have different node counts, but this is always 512 numbers.
    """
    x = (np.arange(GRID[0]) + 0.5) / GRID[0] * LX
    y = (np.arange(GRID[1]) + 0.5) / GRID[1] * LY
    X, Y = np.meshgrid(x, y, indexing="ij")
    return plate.hole_distance(np.column_stack([X.ravel(), Y.ravel()]))


def simulate(split, i):
    """One simulation. The random numbers depend only on (split, i)."""
    rng = np.random.default_rng([2026, list(SPLITS).index(split), i])
    while True:
        plate = random_plate(rng, SPLITS[split][1])
        mesh = make_mesh(plate)
        if quality(mesh.nodes, mesh.tris).min() > 0.3:       # reject bad meshes
            break
    Bi = 10 ** rng.uniform(0, 2)            # log-uniform between 1 and 100
    beta = rng.uniform(0, 1.5)
    heating = random_heating(rng)
    fem = HeatFEM(mesh)
    theta = fem.solve(Bi, beta, heating)
    return dict(
        nodes=mesh.nodes, tris=mesh.tris, node_tag=mesh.node_tag,
        hole_dist=np.maximum(plate.hole_distance(mesh.nodes), 0),
        theta=theta.T,                                   # (N, 31)
        row=fem.row, col=fem.col, M=fem.M, R=fem.R,      # graph and matrices
        Bi=np.array([Bi]), beta=np.array([beta]),
        heating=heating[None], shape=shape_on_grid(plate)[None],
    )


def save(path, sims):
    """Join simulations end to end; *_ptr says where each one starts."""
    out = {}
    for key in sims[0]:
        parts = [s[key] for s in sims]
        joined = np.concatenate(parts)
        out[key] = joined.astype(np.float32 if joined.dtype.kind == "f" else np.int32)
        out[key + "_ptr"] = np.cumsum([0] + [len(p) for p in parts])
    np.savez_compressed(path + ".tmp.npz", **out)
    os.replace(path + ".tmp.npz", path)                  # never leaves half a file


def load(split):
    """Return a list with one dict per simulation."""
    with np.load(os.path.join(DATA, split + ".npz")) as f:
        raw = {k: f[k] for k in f.files}
    keys = [k for k in raw if not k.endswith("_ptr")]
    return [{k: raw[k][raw[k + "_ptr"][i]:raw[k + "_ptr"][i + 1]] for k in keys}
            for i in range(len(raw["Bi"]))]


# ---------------------------------------------------------- simple baseline
X_BINS = np.linspace(0, LX, 21)


def average_profile(train):
    """Average training temperature at every x and time. Ignores the inputs."""
    x = np.concatenate([s["nodes"][:, 0] for s in train])
    theta = np.concatenate([s["theta"] for s in train])
    which = np.argmin(np.abs(x[:, None] - X_BINS), axis=1)
    return np.array([theta[which == b].mean(axis=0) for b in range(len(X_BINS))])


def profile_error(profile, s):
    """Relative L2 error in percent when always predicting the average."""
    guess = np.array([np.interp(s["nodes"][:, 0], X_BINS, column) for column in profile.T]).T
    return 100 * np.linalg.norm(guess - s["theta"]) / np.linalg.norm(s["theta"])


if __name__ == "__main__":
    import time
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(DATA, exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    guard, start = CoolGuard(), time.time()
    for split, (n, _) in SPLITS.items():
        path = os.path.join(DATA, split + ".npz")
        if os.path.exists(path):
            print(f"{split}: already there, skipping")
            continue
        sims = []
        for i in range(n):
            sims.append(simulate(split, i))
            guard.rest()
            if (i + 1) % 40 == 0:
                print(f"  {split}: {i + 1}/{n}, {time.time() - start:.0f} s", flush=True)
        save(path, sims)
        print(f"{split}: {n} simulations done, {time.time() - start:.0f} s", flush=True)

    data = {split: load(split) for split in SPLITS}
    profile = average_profile(data["train"])
    print("\nsplit   sims  nodes     Bi           beta        error of the average profile")
    for split, sims in data.items():
        assert all(np.isfinite(s["theta"]).all() and s["row"].max() == len(s["nodes"]) - 1
                   for s in sims)
        N = [len(s["nodes"]) for s in sims]
        Bi, beta = ([s[k][0] for s in sims] for k in ("Bi", "beta"))
        print(f"{split:6s} {len(sims):4d}  {min(N)}-{max(N)}  {min(Bi):4.1f}-{max(Bi):4.1f}  "
              f"{min(beta):.2f}-{max(beta):.2f}   {np.mean([profile_error(profile, s) for s in sims]):.0f}%")

    change = np.mean([(np.diff(s["theta"], axis=1)[s["node_tag"] != HEATED] ** 2).mean(axis=0)
                      for s in data["train"]], axis=0)
    share = 100 * change / change.sum()
    print(f"\nlargest share of the squared change in one time step: {share.max():.0f}%")

    fig, axes = plt.subplots(3, 4, figsize=(15, 6.6), layout="constrained")
    t = np.arange(31) * DT_FRAME
    for ax, split in zip(axes[0], SPLITS):
        for s in data[split][:20]:
            ax.plot(t, s["heating"][0], lw=1, alpha=0.6, color="#d1495b")
        ax.set(title=f"{split}: 20 heating curves", xlabel="time", ylim=(0, 1.05))
    axes[0, 0].set_ylabel("edge temperature")
    for row, split in zip(axes[1:], ("train", "slots")):
        for ax, s in zip(row, data[split]):
            im = ax.tricontourf(*s["nodes"].T, s["tris"], np.clip(s["theta"][:, -1], 0, 1),
                                levels=np.linspace(0, 1, 21), cmap="inferno")
            ax.set(aspect="equal", title=f"{split}: Bi = {s['Bi'][0]:.0f}, beta = {s['beta'][0]:.1f}")
            ax.axis("off")
    fig.colorbar(im, ax=axes[1:], label="temperature at t = 0.3", shrink=0.8)
    fig.savefig("figures/dataset.png", dpi=120)