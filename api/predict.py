"""
Web function: receives a plate, returns the GNN and FEM temperatures.

On Vercel it answers POST /api/predict.
Locally:  python api/predict.py     -> the whole website on http://localhost:8000
"""
import json
import sys
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from fem import HeatFEM, N_FRAMES, T_END, smoothstep
from mesh import LX, LY, Plate, make_mesh
from numpy_gnn import NumpyGNN

GAP = 0.05
MODEL = NumpyGNN(ROOT / "api" / "gnn.npz")


def number(value, low, high, name):
    """Never trust input from the internet: check type and range."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{name} must be a number from {low} to {high}.")
    return float(value)


def read_request(data):
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object.")
    raw = data.get("channels")
    if not isinstance(raw, list) or not 1 <= len(raw) <= 3:
        raise ValueError("Send one to three channels.")
    channels = []
    for i, c in enumerate(raw, 1):
        if not isinstance(c, list) or len(c) != 3:
            raise ValueError("Each channel needs x, y and radius.")
        x, y = number(c[0], 0, LX, "x"), number(c[1], 0, LY, "y")
        r = number(c[2], 0.05, 0.09, "Radius")
        if min(x, LX - x, y, LY - y) < r + GAP - 1e-6:
            raise ValueError(f"Channel {i} is too close to the edge.")
        for j, (x2, y2, r2) in enumerate(channels, 1):
            if np.hypot(x - x2, y - y2) < r + r2 + GAP - 1e-6:
                raise ValueError(f"Channels {j} and {i} are too close to each other.")
        channels.append((x, y, r))
    return (channels, number(data.get("Bi"), 1, 100, "Bi"), number(data.get("beta"), 0, 1.5, "beta"),
            number(data.get("level1"), 0.5, 1, "level1"), number(data.get("level2"), 0.5, 1, "level2"))


def predict(data):
    channels, Bi, beta, level1, level2 = read_request(data)
    t = np.linspace(0, T_END, N_FRAMES + 1)
    heating = level1 * smoothstep(t / 0.06) + (level2 - level1) * smoothstep((t - 0.15) / 0.05)
    plate = Plate([(np.array([x, y]), np.array([x, y]), r) for x, y, r in channels])
    mesh = make_mesh(plate)

    start = time.perf_counter()
    fem = HeatFEM(mesh)
    truth = fem.solve(Bi, beta, heating, substeps=4).T
    fem_ms = 1000 * (time.perf_counter() - start)
    start = time.perf_counter()
    guess = MODEL.rollout(dict(
        nodes=mesh.nodes, node_tag=mesh.node_tag, row=fem.row, col=fem.col, heating=heating[None],
        hole_dist=np.maximum(plate.hole_distance(mesh.nodes), 0), Bi=[Bi], beta=[beta]))
    gnn_ms = 1000 * (time.perf_counter() - start)

    pack = lambda theta: np.round(1000 * theta.T).astype(int).tolist()     # frames x nodes
    return dict(nodes=np.round(mesh.nodes, 4).tolist(), tris=mesh.tris.tolist(),
                fem=pack(truth), gnn=pack(guess), heating=np.round(heating, 4).tolist(),
                error=100 * float(np.linalg.norm(guess - truth) / np.linalg.norm(truth)),
                fem_ms=fem_ms, gnn_ms=gnn_ms)


class handler(BaseHTTPRequestHandler):
    def answer(self, status, body, kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 5000:
                raise ValueError("Request is empty or too large.")
            status, result = 200, predict(json.loads(self.rfile.read(length)))
        except ValueError as problem:                    # includes broken JSON
            status, result = 400, dict(message=str(problem))
        self.answer(status, json.dumps(result, separators=(",", ":")).encode())

    def do_GET(self):
        self.answer(405, b'{"message":"Send a POST request."}')


if __name__ == "__main__":
    from http.server import ThreadingHTTPServer

    class local(handler):
        def do_GET(self):
            if self.path == "/":
                self.answer(200, (ROOT / "public" / "index.html").read_bytes(), "text/html; charset=utf-8")
            else:
                self.answer(404, b"{}")

    print("Open http://localhost:8000   (Ctrl+C stops it)")
    try:
        ThreadingHTTPServer(("127.0.0.1", 8000), local).serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
