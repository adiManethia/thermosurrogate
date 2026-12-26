# Learning transient heat flow on changing geometries

A plate is heated along its left edge while cooling channels remove heat. This project trains neural networks to predict the full temperature field over time, for channel layouts and heating curves they have never seen.

**Main result:** a graph neural network trained on 160 simulations predicts complete 30-step simulations with **2.4% error on new layouts** and **3.3% on slot-shaped channels**, a kind of shape it never saw in training.

![FEM, GNN and DeepONet on the plate with the median GNN error](figures/examples.png)

*Final temperature for the test plate (top) and slot plate (bottom) with the median GNN error.*

## What is inside

- **Geometry and meshing:** signed distance functions and a spring-based triangle mesher in NumPy and SciPy.
- **Physics:** a finite element solver for nonlinear, transient heat conduction, checked against exact solutions.
- **Data:** 220 simulations with random channels, cooling, conductivity and heating curves.
- **Models:** a message-passing GNN, the same GNN with a physics loss, a DeepONet and a PINN.
- **Evaluation:** three random seeds, unseen shapes, simple baselines and a fair speed comparison.

[THEORY.md](THEORY.md) explains all of it step by step, with small examples to calculate by hand.

## The problem

$$\frac{\partial \theta}{\partial t} = \nabla\cdot\big((1 + \beta\theta)\,\nabla\theta\big)$$

The left edge follows a heating curve $\theta = g(t)$. The channels remove heat with strength Bi. All other edges are insulated. Each simulation has about 270 nodes and 31 frames, roughly 8,500 values to predict.

## Results

Relative $L_2$ error over the whole simulation: average over three seeds (lowest to highest seed). 20 plates per column.

| Model | New layouts | New kind of shape (slots) |
|---|---|---|
| **GNN + physics, 160 plates** | **2.4%** (2.3 to 2.5) | **3.3%** (3.3 to 3.4) |
| GNN, 160 plates | 2.6% (2.4 to 2.7) | 3.4% (3.2 to 3.5) |
| GNN + physics, 20 plates | 4.9% (4.8 to 4.9) | 7.1% (6.9 to 7.4) |
| GNN, 20 plates | 4.9% (4.4 to 5.2) | 7.3% (7.1 to 7.4) |
| DeepONet, 160 plates | 7.0% (6.9 to 7.2) | 7.7% (7.4 to 8.0) |
| GNN without messages (one seed) | 62.9% | 63.1% |
| *Average training temperature* | *35.3%* | *33.0%* |

![Errors of all models](figures/comparison.png)

**What we learned**

1. **The GNN needs little data.** With 20 training plates it is more accurate on new layouts than the DeepONet with 160.
2. **The physics loss made no clear difference.** Its average is slightly lower with 160 plates, but the seed ranges overlap. With 20 plates, where we expected it to help most, there is no gain on new layouts.
3. **The temperature difference between neighbours is the key input.** In a prototype test without it, the GNN stayed at 56% error. With it, 13% after the same short training.
4. **The PINN reaches 0.69% without any training data**, but only for one plate, after 2.8 minutes of training. A new plate means training again.

### Speed

| Method | Time per plate | Error |
|---|---|---|
| FEM, as used for the dataset | 311 ms | reference |
| FEM, large time steps | 52 ms | 0.9% |
| GNN, one plate | 26 ms | 2.4% |
| GNN, 20 plates at once | 9.4 ms | 2.4% |
| DeepONet, 20 plates at once | 0.8 ms | 7.0% |

The fair comparison is with FEM using large time steps: the GNN is 2 times faster for one plate and about 5.5 times faster for 20 plates at once, but less accurate. The models ran on an RTX 4050 Laptop GPU and FEM on one CPU thread. Meshing, data generation and training time are not included. For a 2D problem this small, FEM remains a very good choice.

## Is the solver correct?

| Check | Error |
|---|---|
| Linear, against the exact series solution ($t = 0.05$ / $t = 0.30$) | 0.61% / 0.09% |
| Nonlinear steady state, against the exact solution | 0.004% |
| Dataset setting against 1,001 nodes and 4 times smaller steps | 0.35% |

## Run it

**The website**, on your own computer (NumPy and SciPy are enough):

```bash
pip install -r requirements.txt
python api/predict.py            # then open http://localhost:8000
```

**Everything else.** Install PyTorch with GPU support from [pytorch.org](https://pytorch.org) first, then run from the project folder:

```bash
pip install -r requirements-train.txt
python src/fem.py                # check the solver
python src/dataset.py            # 220 simulations, about 4 minutes
python src/evaluate.py           # test the included weights

rm -r results/runs               # only if you want to train again
python src/train.py --all        # 16 models, about 40 minutes
python src/pinn.py               # about 3 minutes
python src/export.py             # save the GNN for the website
```

Long scripts take regular breaks and pause when the CPU or GPU gets hot (`src/laptop.py`).

## Structure

```
public/           web page
api/predict.py    web function: mesh, GNN and FEM for one plate
api/gnn.npz       weights of the GNN on the website
THEORY.md         theory, maths and worked examples
src/mesh.py       geometry and meshing
src/fem.py        nonlinear transient FEM solver
src/dataset.py    simulations and splits
src/models.py     GNN and DeepONet
src/physics.py    physics loss
src/train.py      training with several seeds
src/pinn.py       PINN for one plate
src/evaluate.py   test results, timing, figures
src/numpy_gnn.py  the trained GNN without PyTorch
src/export.py     saves it and checks it against PyTorch
results/          tables, training logs and weights
```

## The website

The page sends the channel positions to a small Python function on Vercel. It creates the mesh, runs the GNN and the FEM solver, and returns both temperature fields. PyTorch would make this function very large, so the trained GNN is rewritten in plain NumPy. `src/export.py` checks that both versions give the same answer.

## Limitations

- Two dimensions, one plate size and small meshes.
- One kind of physics. No fluid flow in the channels, only a cooling condition on their walls.
- Tested inside the training ranges of cooling, conductivity and heating. Only the shape goes beyond them.
- 20 test plates per group and three seeds, so small differences between models should not be over-interpreted.
- The worst slot plate has an error of 7.9% with the best model.

## References

- Pfaff et al., *Learning Mesh-Based Simulation with Graph Networks*, ICLR 2021
- Lu et al., *Learning nonlinear operators via DeepONet*, Nature Machine Intelligence, 2021
- Raissi et al., *Physics-informed neural networks*, Journal of Computational Physics, 2019
- Persson and Strang, *A Simple Mesh Generator in MATLAB*, SIAM Review, 2004
