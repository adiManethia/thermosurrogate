"""
The models that learn from the FEM data.

    HeatGNN    mesh + temperature now               ->  temperature one step later
    DeepONet   shape, heating curve, Bi, beta + (x, y, t)  ->  temperature there

HeatGNN(messages=False) is the baseline that cannot see its neighbours.

Run from the project folder:
    python src/models.py     -> five self-tests (about a minute, then done)
"""
from laptop import CoolGuard, limit_threads
limit_threads(2)

import numpy as np
import torch
import torch.nn as nn

from dataset import GRID
from fem import DT_FRAME, N_FRAMES, T_END
from mesh import HEATED, LX, LY

EDGE_SCALE = 0.045        # typical edge length
DIFF_SCALE = 0.05         # typical temperature difference between neighbours


# ------------------------------------------------------------------- data
def to_graph(sim, device="cpu"):
    """Turn one simulation from dataset.load() into tensors."""
    f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
    i = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long, device=device)
    n = len(sim["nodes"])
    tag = i(sim["node_tag"])
    settings = f([[np.log10(sim["Bi"][0]), sim["beta"][0]]])           # (1, 2)
    return dict(
        n=n, pos=f(sim["nodes"]), theta=f(sim["theta"]), hot=tag == HEATED,
        # Inputs that never change: node type, channel distance, log10(Bi), beta
        static=torch.cat([nn.functional.one_hot(tag, 4).float(),
                          f(sim["hole_dist"])[:, None], settings.expand(n, 2)], dim=1),
        row=i(sim["row"]), col=i(sim["col"]), tris=i(sim["tris"]),
        M=f(sim["M"]), R=f(sim["R"]),
        settings=settings, heating=f(sim["heating"]),
        shape=f(sim["shape"]).reshape(1, *GRID),
    )


def collate(graphs):
    """Join plates into one big graph with no edges between them.

    If plate A has 250 nodes, node 0 of plate B becomes node 250.
    """
    sizes = [g["n"] for g in graphs]
    shift = np.cumsum([0] + sizes)
    out = {k: torch.cat([g[k] for g in graphs])
           for k in ("pos", "theta", "hot", "static", "M", "R", "settings", "heating", "shape")}
    for k in ("row", "col", "tris"):
        out[k] = torch.cat([g[k] + int(s) for g, s in zip(graphs, shift)])
    device = out["pos"].device
    out["n"], out["n_graphs"] = int(shift[-1]), len(graphs)
    out["plate"] = torch.repeat_interleave(          # which plate a node belongs to
        torch.arange(len(sizes), device=device), torch.tensor(sizes, device=device))

    edge = out["row"] != out["col"]                  # the diagonal is not an edge
    out["dst"], out["src"] = out["row"][edge], out["col"][edge]
    rel = (out["pos"][out["src"]] - out["pos"][out["dst"]]) / EDGE_SCALE
    out["edge_static"] = torch.cat([rel, rel.norm(dim=1, keepdim=True)], dim=1)
    return out


# ----------------------------------------------------------------- models
def mlp(n_in, n_hidden, n_out, depth=1):
    layers = [nn.Linear(n_in, n_hidden), nn.SiLU()]
    for _ in range(depth - 1):
        layers += [nn.Linear(n_hidden, n_hidden), nn.SiLU()]
    return nn.Sequential(*layers, nn.Linear(n_hidden, n_out))


class MessagePassing(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.edge_mlp = mlp(3 * dim, dim, dim)
        self.node_mlp = mlp(2 * dim, dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, e, src, dst):
        total = torch.zeros_like(h)
        if e is not None:
            message = self.edge_mlp(torch.cat([h[dst], h[src], e], dim=1))
            total = total.index_add(0, dst, message)           # sum at each node
        return h + self.norm(self.node_mlp(torch.cat([h, total], dim=1)))


class HeatGNN(nn.Module):
    def __init__(self, dim=64, n_layers=6, change_scale=1.0, messages=True):
        super().__init__()
        self.messages = messages
        self.node_encoder = mlp(1 + 7, dim, dim)
        self.edge_encoder = mlp(3 + 1, dim, dim) if messages else None
        self.layers = nn.ModuleList(MessagePassing(dim) for _ in range(n_layers))
        self.decoder = mlp(dim, dim, 1)
        # Typical temperature change in one step; stored with the weights.
        self.register_buffer("change_scale", torch.tensor(float(change_scale)))

    def forward(self, g, theta, edge_temperature):
        """theta: (N,) now. edge_temperature: (plates,) heating at the next step."""
        # The heated edge is known, so set it first. Heat then flows from it.
        theta = torch.where(g["hot"], edge_temperature[g["plate"]], theta)
        h = self.node_encoder(torch.cat([theta[:, None], g["static"]], dim=1))
        e = None
        if self.messages:
            # Heat flow is driven by differences, so give them to the network.
            diff = (theta[g["src"]] - theta[g["dst"]]) / DIFF_SCALE
            e = self.edge_encoder(torch.cat([g["edge_static"], diff[:, None]], dim=1))
        for layer in self.layers:
            h = layer(h, e, g["src"], g["dst"])
        change = self.change_scale * self.decoder(h)[:, 0]
        return torch.where(g["hot"], theta, theta + change)

    @torch.no_grad()
    def rollout(self, g):
        """Start cold and feed predictions back in. Returns (N, 31)."""
        frames = [g["theta"][:, 0]]
        for k in range(1, N_FRAMES + 1):
            frames.append(self(g, frames[-1], g["heating"][:, k]))
        return torch.stack(frames, dim=1)


class DeepONet(nn.Module):
    """theta(x, y, t) = sum_k branch_k(problem) * trunk_k(x, y, t) + bias"""

    def __init__(self, dim=96, p=64):
        super().__init__()
        conv = lambda a, b: [nn.Conv2d(a, b, 3, stride=2, padding=1), nn.SiLU()]
        self.shape_encoder = nn.Sequential(            # 32x16 -> 4x2 with 32 channels
            *conv(1, 8), *conv(8, 16), *conv(16, 32), nn.Flatten())
        n_heating = N_FRAMES + 1
        self.branch = mlp(32 * 4 * 2 + n_heating + 2, 2 * dim, p, depth=2)
        self.trunk = mlp(3, dim, p, depth=4)
        self.bias = nn.Parameter(torch.zeros(()))
        self.p = p

    def forward(self, g, xyt, plate):
        """xyt: (Q, 3) points; plate: (Q,) which plate each point belongs to."""
        problem = torch.cat([self.shape_encoder(4 * g["shape"][:, None]),
                             g["heating"], g["settings"]], dim=1)
        b = self.branch(problem)                                     # (plates, p)
        scale = xyt.new_tensor([2 / LX, 2 / LY, 2 / T_END])
        tau = self.trunk(xyt * scale - 1)                            # (Q, p)
        return (b[plate] * tau).sum(dim=1) / self.p ** 0.5 + self.bias

    @torch.no_grad()
    def rollout(self, g):
        """Same output as HeatGNN.rollout, but every time is predicted directly."""
        frames = [g["theta"][:, 0]]
        for k in range(1, N_FRAMES + 1):
            t = torch.full_like(g["pos"][:, :1], k * DT_FRAME)
            pred = self(g, torch.cat([g["pos"], t], dim=1), g["plate"])
            frames.append(torch.where(g["hot"], g["heating"][g["plate"], k], pred))
        return torch.stack(frames, dim=1)


def build_from_file(path, device="cpu"):
    """Load trained weights written by train.py."""
    saved = torch.load(path, map_location=device)
    model = DeepONet() if saved["kind"] == "deeponet" else HeatGNN(messages=saved["kind"] == "gnn")
    model.load_state_dict(saved["state"])
    return model.to(device).eval()


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def typical_change(graphs):
    """Root mean square temperature change per step, away from the heated edge."""
    d = torch.cat([g["theta"].diff(dim=1)[~g["hot"]].ravel() for g in graphs])
    return d.square().mean().sqrt().item()


if __name__ == "__main__":
    import time
    from dataset import load
    from laptop import cpu_temp, gpu_temp

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", torch.cuda.get_device_name(0) if device == "cuda" else "cpu")
    guard = CoolGuard()
    graphs = [to_graph(s, device) for s in load("train")[:8]]
    g = collate(graphs)
    scale = typical_change(graphs)
    now, later, edge = g["theta"][:, 10], g["theta"][:, 11], g["heating"][:, 11]

    # Test 1: batching must not change the prediction for a plate
    gnn = HeatGNN(change_scale=scale).to(device)
    n0 = graphs[0]["n"]
    with torch.no_grad():
        alone = gnn(collate(graphs[:1]), graphs[0]["theta"][:, 10], edge[:1])
        batched = gnn(g, now, edge)[:n0]
    print(f"1. alone or in a batch: largest difference {(alone - batched).abs().max():.1e}")
    assert torch.allclose(alone, batched, atol=1e-4)

    # Test 2: one layer reaches the direct neighbours only
    one = HeatGNN(n_layers=1, change_scale=scale).to(device)
    middle = (g["pos"][:n0] - g["pos"].new_tensor([0.9, 0.25])).norm(dim=1)
    free = middle.argmin()                          # a node far from the heated edge
    poked = now.clone()
    poked[free] += 0.1
    with torch.no_grad():
        moved = (one(g, poked, edge) - one(g, now, edge)).abs() > 1e-6
    neighbours = torch.zeros_like(moved)
    neighbours[g["dst"][g["src"] == free]] = True
    neighbours[free] = True
    print(f"2. one layer: change at 1 node reached {int(moved.sum())} nodes, "
          f"itself and its neighbours: {int(neighbours.sum())}")
    assert not (moved & ~neighbours).any()

    # Test 3: can the GNN learn from changing batches, not only one fixed batch?
    opt = torch.optim.Adam(gnn.parameters(), lr=1e-3)
    node = torch.arange(g["n"], device=device)
    losses, start = [], time.time()
    for step in range(400):
        k = torch.randint(0, N_FRAMES, (8,), device=device)
        a, b = g["theta"][node, k[g["plate"]]], g["theta"][node, k[g["plate"]] + 1]
        pred = gnn(g, a, g["heating"][torch.arange(8, device=device), k + 1])
        loss = ((pred - b) / scale)[~g["hot"]].square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step == 99:
            speed = (time.time() - start) / 100
        guard.rest()
    first, last = np.mean(losses[:50]), np.mean(losses[-50:])
    print(f"3. HeatGNN  ({n_params(gnn):,} parameters): loss {first:.3f} -> {last:.3f}, "
          f"about {1000 * speed:.0f} ms per step including breaks")
    assert last < 0.7 * first

    # Test 4: the same for DeepONet
    net = DeepONet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    losses = []
    for step in range(400):
        i = torch.randint(0, g["n"], (4096,), device=device)
        k = torch.randint(1, N_FRAMES + 1, (4096,), device=device)
        xyt = torch.cat([g["pos"][i], k[:, None] * DT_FRAME], dim=1)
        loss = (net(g, xyt, g["plate"][i]) - g["theta"][i, k]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        guard.rest()
    print(f"4. DeepONet ({n_params(net):,} parameters): loss "
          f"{np.mean(losses[:20]):.4f} -> {np.mean(losses[-20:]):.5f}")
    assert np.mean(losses[-20:]) < 0.3 * np.mean(losses[:20])

    # Test 5: complete predictions have the right shape
    assert gnn.rollout(g).shape == net.rollout(g).shape == g["theta"].shape
    print("5. rollout shapes: OK")
    if device == "cuda":
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print(f"temperature now: CPU {cpu_temp()} C, GPU {gpu_temp()} C")
    print("all tests passed")
