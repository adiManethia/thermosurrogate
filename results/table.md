| Model | New layouts (test) | New kind of shape (slots) |
|---|---|---|
| GNN + physics, 160 plates | 2.4% (2.3 to 2.5) | 3.3% (3.3 to 3.4) |
| GNN, 160 plates | 2.6% (2.4 to 2.7) | 3.4% (3.2 to 3.5) |
| GNN + physics, 20 plates | 4.9% (4.8 to 4.9) | 7.1% (6.9 to 7.4) |
| GNN, 20 plates | 4.9% (4.4 to 5.2) | 7.3% (7.1 to 7.4) |
| DeepONet, 160 plates | 7.0% (6.9 to 7.2) | 7.7% (7.4 to 8.0) |
| GNN without messages | 62.9% | 63.1% |
| Average training temperature | 35.3% | 33.0% |

| Method | Time per plate | Error |
|---|---|---|
| FEM, dataset setting | 311 ms | reference |
| FEM, large steps | 52 ms | 0.9% |
| GNN + physics, one plate | 26 ms | 2.4% |
| GNN + physics, 20 plates at once | 9.4 ms | 2.4% |
| DeepONet, one plate | 12 ms | 7.0% |
| DeepONet, 20 plates at once | 0.8 ms | 7.0% |
