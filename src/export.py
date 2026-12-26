"""
Saves the trained GNN for the website and checks the NumPy version against PyTorch.

Run:  python src/export.py     -> api/gnn.npz
"""
from laptop import limit_threads
limit_threads(2)

import os

import numpy as np

from dataset import load
from models import build_from_file, collate, to_graph
from numpy_gnn import NumpyGNN

SOURCE, TARGET = "results/weights/gnn_160_phys_s0.pt", "api/gnn.npz"

if __name__ == "__main__":
    model = build_from_file(SOURCE)
    os.makedirs("api", exist_ok=True)
    np.savez_compressed(TARGET, **{k: v.numpy().astype(np.float32) for k, v in model.state_dict().items()})
    small = NumpyGNN(TARGET)
    worst, errors = 0.0, []
    for s in load("test"):
        torch_answer = model.rollout(collate([to_graph(s)])).numpy()
        numpy_answer = small.rollout(s)
        worst = max(worst, float(np.abs(torch_answer - numpy_answer).max()))
        errors.append(100 * np.linalg.norm(numpy_answer - s["theta"]) / np.linalg.norm(s["theta"]))
    print(f"saved {TARGET}, {os.path.getsize(TARGET) / 1e6:.1f} MB")
    print(f"largest difference between PyTorch and NumPy: {worst:.1e}")
    print(f"NumPy version, error on the test plates: {np.mean(errors):.1f}%")
    assert worst < 1e-3, "the two versions do not agree"
