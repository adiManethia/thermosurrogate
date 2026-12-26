# Learning heat flow on changing geometries

A plate has cooling channels running through it. Its left edge is heated along a
curve that changes over time. **Can a neural network predict the temperature
everywhere and at every moment, for channel layouts and heating curves it has
never seen?**

| Concept | Where it appears |
|---|---|
| Geometric | Every sample has its own channel layout and mesh |
| Spatiotemporal | The temperature field evolves over 30 time steps |
| Physical | Data from our own FEM solver, and physics in the training loss |
| High-dimensional | About 270 nodes x 31 frames = roughly 8,500 values per simulation |
| Nonlinear | Conductivity depends on temperature |

**The short answer:** yes. A graph neural network trained on 160 simulations reaches 2.4%
error on new layouts and 3.3% on a kind of channel it never saw.

| Part | Sections | Topics |
|---|---|---|
| 1. Making the data | 1 to 6 | Geometry, meshing, physics, FEM, checks |
| 2. Learning from the data | 7 to 9 | Dataset, GNN, DeepONet |
| 3. Training, physics and results | 10 to 16 | Training, physics loss, PINN, evaluation, website, results |

Each section names the file it explains. The examples are small enough to calculate by hand.

---

# Part 1: Making the data

## 1. Geometry: signed distance functions (`mesh.py`)

A signed distance function (SDF) gives the distance from a point to a boundary:
negative in the material, zero on the boundary, positive outside.

- Circle with centre $c$ and radius $r$: $d(p) = \lVert p - c\rVert - r$
- Slot: distance to a line segment, minus $r$
- Plate (valid inside): $d(p) = -\min(x,\ L_x - x,\ y,\ L_y - y)$
- Plate minus hole: $d = \max(d_\text{plate},\ -d_\text{hole})$

The gradient $\nabla d$ points straight out of the material. A point that has
escaped goes back to the boundary with $p \leftarrow p - d\,\nabla d$.

**Example.** Plate $1 \times 0.5$, hole at $(0.5, 0.25)$ with $r = 0.1$, point
$(0.3, 0.25)$.

1. Plate: $-\min(0.3, 0.7, 0.25, 0.25) = -0.25$
2. Hole: $0.2 - 0.1 = 0.1$
3. Combined: $\max(-0.25, -0.1) = -0.1$

The point is in the material and 0.1 away from the hole.

## 2. Meshing (`mesh.py`)

FEM needs the shape split into triangles: small ones near the channels, where
temperature changes quickly, and larger ones elsewhere. The mesher treats every
edge as a compressed spring:

1. Scatter points, more densely near channels.
2. Connect them (Delaunay) and drop triangles inside the channels.
3. Edges that are too short push their two nodes apart.
4. Nodes pushed outside are pulled back with the SDF.
5. Repeat and keep the best mesh.

**Example.** An edge is 0.010 long but should be 0.016. The force is 0.006. We
move each node by $0.2 \times 0.006 = 0.0012$.

**Triangle quality** for area $A$ and sides $a, b, c$:

$$q = \frac{4\sqrt{3}\,A}{a^2 + b^2 + c^2}$$

$q = 1$ is equilateral and $q \to 0$ is a useless sliver. For a right triangle
with legs 1 and 1: $q = 4\sqrt3 \cdot 0.5 / (1 + 1 + 2) = 0.87$.

![Three meshes](figures/mesh.png)

## 3. The physics

$$\frac{\partial \theta}{\partial t} = \nabla\cdot\big(k(\theta)\,\nabla\theta\big),
\qquad k(\theta) = 1 + \beta\,\theta$$

| Where | Condition | Meaning |
|---|---|---|
| Left edge | $\theta = g(t)$ | Follows the heating curve |
| Channels | $-k\,\nabla\theta\cdot n = \mathrm{Bi}\,\theta$ | Coolant at $\theta = 0$ removes heat |
| Other edges | $k\,\nabla\theta\cdot n = 0$ | Insulated |
| Start | $\theta = 0$ | Cold plate |

Everything is dimensionless. Instead of many material constants, two numbers
remain:

- **Bi** (Biot number), 1 to 100: how strongly the channels cool.
- **β**, 0 to 1.5: how much conductivity rises with temperature. $\beta = 0$ is
  the ordinary linear heat equation.

**What nonlinear means.** In a linear problem, doubling the heating doubles the
temperature everywhere. Here it doesn't, because the hotter material also
conducts better.

## 4. The finite element method (`fem.py`)

**Step 1: weak form.** Multiply by a test function $v$ that is zero on the heated
edge, integrate over the plate, and integrate by parts:

$$\int_\Omega v\,\frac{\partial\theta}{\partial t}
+ \int_\Omega k(\theta)\,\nabla v\cdot\nabla\theta
+ \mathrm{Bi}\int_{\Gamma_\text{ch}} v\,\theta = 0$$

This leaves only first derivatives, so piecewise linear functions are allowed.
The cooling condition enters by itself through the last term.

**Step 2: discretise.** Write $\theta = \sum_j \theta_j\,\phi_j$, where $\phi_j$
is 1 at node $j$, 0 at all other nodes and linear in between:

$$M\,\dot\theta + \big(K(\theta) + \mathrm{Bi}\,R\big)\,\theta = 0$$

| Matrix | Entries | Job |
|---|---|---|
| $M$ | $\int \phi_i\,\phi_j$ | Stores heat |
| $K$ | $\int k\,\nabla\phi_i\cdot\nabla\phi_j$ | Conducts heat |
| $R$ | $\int_{\Gamma_\text{ch}} \phi_i\,\phi_j$ | Removes heat at channels |

**Example: one triangle** with nodes $(0,0), (1,0), (0,1)$, area $0.5$ and $k = 1$.

1. Shape functions: $\phi_1 = 1 - x - y$, $\phi_2 = x$, $\phi_3 = y$
2. Gradients: $(-1,-1)$, $(1,0)$, $(0,1)$
3. $K_{ij} = A\,\nabla\phi_i\cdot\nabla\phi_j$, for example $K_{12} = 0.5\cdot(-1) = -0.5$

```math
K = \begin{bmatrix} 1 & -0.5 & -0.5 \\ -0.5 & 0.5 & 0 \\ -0.5 & 0 & 0.5 \end{bmatrix}
\qquad
M = \frac{1}{24}\begin{bmatrix} 2 & 1 & 1 \\ 1 & 2 & 1 \\ 1 & 1 & 2 \end{bmatrix}
```

Two quick checks: every row of $K$ sums to 0 (a uniform temperature conducts no
heat), and all entries of $M$ add up to 0.5, the area.

**Step 3: assembly.** Do this for every triangle and add each small matrix into
the big one at its node numbers. In the code this is one product:
`assemble_K @ k`, where `k` holds the conductivity of every triangle. When the
temperature changes, only `k` has to be recalculated.

**Step 4: time.** Backward Euler evaluates everything at the new time:

$$\big(M + \Delta t\,(K(\theta^{n+1}) + \mathrm{Bi}\,R)\big)\,\theta^{n+1} = M\,\theta^n$$

*Why not the simpler forward Euler?* Take $\dot\theta = -50\,\theta$, start at 1
and use $\Delta t = 0.1$. The exact result is 0.007. Forward Euler gives
$1 - 5 = -4$ and explodes. Backward Euler gives $1/(1+5) = 0.17$: not accurate
with such a large step, but stable.

**Step 5: the nonlinearity.** $K$ depends on the temperature we are looking for.
*Picard iteration* solves this by guessing and correcting: use the latest
temperature to build $K$, solve, and repeat until nothing changes.

**Example.** Solve $(1 + x)\,x = 2$, whose answer is $x = 1$. Repeat
$x \leftarrow 2/(1 + x)$ from $x = 0$:

$$0 \to 2 \to 0.67 \to 1.20 \to 0.91 \to 1.05 \to \dots \to 1$$

## 5. Can we trust the solver?

A surrogate can only be as good as its data, so `fem.py` runs four checks.

1. **The triangle above**, compared with our hand calculation.
2. **Time-dependent and linear.** Without channels, and with the edge switched on
   at once, heat flows only along $x$ and has an exact series solution.
3. **Nonlinear.** Cool the right edge ($x = 1$) and wait until nothing changes. Define
   $F(\theta) = \theta + \tfrac{\beta}{2}\theta^2$. Then $k\,\nabla\theta = \nabla F$,
   so $F$ is simply a straight line in $x$, even though $\theta$ is not.
4. **Resolution.** Compare the dataset settings with a finer mesh and smaller steps.

**Example for check 3** with $\mathrm{Bi} = 5$, $\beta = 1.5$ and
$\theta = 1$ on the left. The heat arriving at the right edge must equal the heat
removed there, $F(1) - F(\theta_R) = \mathrm{Bi}\,\theta_R$:

$$0.75\,\theta_R^2 + 6\,\theta_R - 1.75 = 0 \quad\Rightarrow\quad \theta_R = 0.282$$

| Check | Error |
|---|---|
| 2. Linear, $t = 0.05$ / $t = 0.30$ | 0.61% / 0.09% |
| 3. Nonlinear steady state | 0.004% |
| 4. Against 1,001 nodes and 4x smaller steps | 0.35% |

![Two simulations with the same plate and heating curve](figures/fem.png)

Same plate and same heating curve. Top: weak cooling. Bottom: strong cooling and
temperature-dependent conductivity.

## 6. Check yourself

1. Why does each row of $K$ sum to zero?
2. Why must we repeat the solve when $\beta > 0$, but not when $\beta = 0$?
3. What would happen to the temperature near a channel if Bi became huge?
4. Why do we test against exact solutions, not only against a finer mesh?

<details><summary>Answers</summary>

1. The $\phi_j$ always add up to 1, so their gradients add up to 0.
2. With $\beta = 0$, $K$ does not depend on the temperature, so one solve is exact.
3. The channel wall would be pinned at 0, the coolant temperature.
4. If the equations contain a mistake, the finer mesh repeats the same mistake.

</details>

---

# Part 2: Learning from the data

## 7. The dataset (`dataset.py`)

### What varies

| Input | Range | Sampling |
|---|---|---|
| Channels | 1 to 3, random position and size | Reject overlaps |
| Bi | 1 to 100 | Log-uniform |
| β | 0 to 1.5 | Uniform |
| Heating curve $g(t)$ | Two random levels between 0.5 and 1 | Smooth steps |

**Why log-uniform for Bi?** Going from 1 to 10 changes the physics about as much
as going from 10 to 100. Uniform sampling would put only 9% of the plates below
10. We draw the exponent instead: $\mathrm{Bi} = 10^u$ with $u$ uniform in
$[0, 2]$.

**Example.** $u = 0.5$ gives $\mathrm{Bi} = 3.2$, and $u = 1.5$ gives $31.6$.
Now half of all plates are below 10.

### Splitting without cheating

| Split | Plates | Question |
|---|---|---|
| train | 160, round channels | |
| val | 20, round channels | When do we stop training? |
| test | 20, round channels | Does it work on new layouts and curves? |
| slots | 20, slot channels | Does it work on a new kind of shape? |

We split **whole simulations**. Two neighbouring nodes, or two neighbouring
times, have almost the same temperature. If one were in training and the other in
testing, the model could copy the answer and look far better than it is.

### One mesh, two uses

$M$, $K$ and $R$ have non-zero entries only where two nodes share a triangle, or
on the diagonal. Those pairs `(row, col)` are also the edges of the graph the GNN
will use. **The FEM matrix pattern and the GNN graph are the same thing.**

**Example.** For the single triangle in section 4, the pairs are (0,0), (0,1),
(0,2), (1,0), ... (2,2): nine in total. Three are diagonal, and six are edges, one
in each direction.

### Describing any shape with 512 numbers

A GNN accepts any mesh, but DeepONet needs inputs of a fixed size. We therefore
measure the distance to the nearest channel at $32 \times 16$ fixed points. Round
channels, slots, one channel or three: always 512 numbers.

### Storing meshes of different sizes

We join them end to end and remember where each starts.

**Example.** Plates with 3, 2 and 4 nodes give one array of 9 rows and
`ptr = [0, 3, 5, 9]`. The second plate is `rows[3:5]`.

### Measuring error

$$\text{relative } L_2 = \frac{\lVert \hat\theta - \theta \rVert}{\lVert \theta \rVert}$$

**Example.** Truth $(3, 4)$ and prediction $(3, 3)$: the error is
$\sqrt{0^2 + 1^2} / \sqrt{3^2 + 4^2} = 1/5 = 20\%$.

**The number to beat: 35%.** That is the test error when we ignore every input and
always predict the average training temperature at each $x$ and time. A model that
cannot beat this has learned nothing useful.

![Heating curves and simulations](figures/dataset.png)

### Check yourself

1. Why would splitting by time step make the test error look too good?
2. Why does DeepONet need the $32 \times 16$ grid while the GNN does not?
3. What does the slots split tell us that the test split cannot?

<details><summary>Answers</summary>

1. Test frames would have nearly identical neighbours in the training set.
2. DeepONet has a fixed number of inputs. The GNN works on nodes and edges, so it
   accepts any number of them.
3. Whether the model learned how heat interacts with a boundary, or only what
   round channels look like.

</details>

## 8. Graph neural network (`models.py`, `HeatGNN`)

### FEM is already message passing

Take one simple time step with $k = 1$, away from the channels. Because the rows of $K$ sum to
zero, the FEM equation for node $i$ can be written as

$$\theta_i^{\text{new}} = \theta_i + \frac{\Delta t}{m_i}\sum_{j \in N(i)} (-K_{ij})\,(\theta_j - \theta_i)$$

where $m_i$ is the node's share of the area. In words: *every node looks at how
much warmer its neighbours are, adds this up, and changes accordingly.*

**Example.** The triangle from section 4 with $\theta = (1, 0, 0)$,
$m_i = 0.5/3 = 1/6$ and $\Delta t = 0.05$, so $\Delta t/m_i = 0.3$:

- Node 1: $0.3\,[0.5(0 - 1) + 0.5(0 - 1)] = -0.30 \;\to\; 0.70$
- Node 2: $0.3\,[0.5(1 - 0) + 0] = +0.15 \;\to\; 0.15$
- Node 3: the same $\;\to\; 0.15$

The total is still 1: heat moved, but none was lost.

### The GNN learns this rule

A GNN has the same structure, but small neural networks replace the fixed formula:

$$m_{ij} = \mathrm{MLP}_e(h_i, h_j, e_{ij}) \qquad
h_i \leftarrow h_i + \mathrm{MLP}_v\Big(h_i, \sum_j m_{ij}\Big)$$

| Input | Contents |
|---|---|
| Node | $\theta_i$, node type, distance to a channel, $\log_{10}\mathrm{Bi}$, $\beta$ |
| Edge | Direction and length, **temperature difference $\theta_j - \theta_i$** |
| Output | Change of $\theta_i$ in one time step |

We leave out the absolute position. Physics does not depend on where a node is, only
on its surroundings, so the model cannot simply memorise places.

### Why the temperature difference matters

In theory the network could work out $\theta_j - \theta_i$ itself, because it
receives both temperatures. In practice it did not. In a small test (900 training
steps, validation plates, full prediction over time):

| Edge input | Error |
|---|---|
| Direction and length only | 56% |
| Plus temperature difference | 13% |

Neighbours often differ by only a few hundredths, which is easily lost next to the
much larger temperature itself. The formula above shows that this difference is
exactly what drives heat flow. **Lesson: give a model the quantity the physics
depends on.**

### Why 6 layers

Each layer passes information along one edge. In one step $\Delta t = 0.01$,
heat spreads about $\sqrt{4 k \Delta t}$, which is 0.2 for $k = 1$ and 0.32 for the largest
$k = 2.5$. With edges of about 0.045, that is 4 to 7 edges.

### From one step to a whole simulation

The model predicts one step. For a full simulation we feed its own output back in
30 times. This is called a *rollout*, and small errors can grow during it.

**Example.** If every step added an error of 0.1% in the same direction, 30 steps would
add up to 3%.

### The comparison model

`HeatGNN(messages=False)` gets the same node inputs, but no messages. The gap between
the two shows what the connections in the mesh contribute.

## 9. DeepONet (`models.py`, `DeepONet`)

The GNN moves step by step. A DeepONet learns the whole map at once: from the
**functions** that define the problem (shape and heating curve) to the temperature at
any point and time. Such a map from functions to functions is called an *operator*.

$$\hat\theta(x, y, t) = \sum_{k=1}^{p} b_k(\text{problem})\;\tau_k(x, y, t) + b_0$$

| Part | Reads | Role |
|---|---|---|
| Branch $b$ | Shape grid, heating curve, Bi, β | How much of each pattern |
| Trunk $\tau$ | $x, y, t$ | The patterns themselves |

**Example** with $p = 2$ and $b_0 = 0$: if $b = (2, 1)$ and $\tau = (0.3, 0.1)$, then
$\hat\theta = 2\cdot 0.3 + 1\cdot 0.1 = 0.7$. For another plate, $b$ changes but $\tau$ at
that point stays the same.

| | GNN | DeepONet |
|---|---|---|
| Time | Step by step, errors can grow | Any time directly |
| Shape | The mesh itself | 512 numbers on a grid |
| Knows about neighbours | Yes | No |

### Check yourself

1. Which term in the FEM formula plays the role of the message?
2. Why would one GNN layer not be enough here?
3. Why can DeepONet jump straight to $t = 0.3$ while the GNN cannot?

<details><summary>Answers</summary>

1. $(-K_{ij})(\theta_j - \theta_i)$, the heat flowing from neighbour $j$ to node $i$.
2. In one time step, heat travels 4 to 7 edges, but one layer sees only one.
3. Time is an input of the trunk. The GNN only knows how to go one step forward.

</details>

---

# Part 3: Training, physics and results

## 10. Training (`train.py`)

### The data loss

Pick a plate and a random time, let the GNN predict one step, and compare:

$$\mathcal L_\text{data} = \text{mean}\left(\frac{\hat\theta^{n+1} - \theta^{n+1}}{s}\right)^2$$

$s$ is the typical temperature change in one step (about 0.02). A loss near 1
therefore means "no better than predicting no change".

### Noise: practising on imperfect input

In a rollout the GNN receives its own slightly wrong output. If it only ever saw
perfect input during training, it would not know how to handle that. So we add
small noise to the input but keep the correct target.

**Example.** The truth goes from 0.500 to 0.510. The model sees 0.503 and must
answer 0.510, a change of +0.007 instead of +0.010. It learns to repair errors.

### Choosing the best weights

Ten times during training we run full 30-step simulations on the validation plates and keep
the weights with the smallest error. The one-step loss alone can look good while
errors build up over time.

## 11. Teaching physics (`physics.py`)

The FEM equation for one time step, with everything on one side:

$$r = M\,(\hat\theta^{n+1} - \theta^n) + \Delta t\,\big(K(\hat\theta^{n+1}) + \mathrm{Bi}\,R\big)\,\hat\theta^{n+1}$$

If the prediction obeys the heat equation, $r = 0$. We add its size to the loss:

$$\mathcal L = \mathcal L_\text{data} + \lambda\,\text{mean}\left(\frac{r}{s}\right)^2$$

**Example with one number.** A body cools as $\dot\theta = -5\,\theta$ from
$\theta = 1$ with $\Delta t = 0.1$. Then $r = (\hat\theta - 1) + 0.5\,\hat\theta$.

- Guess $0.70$: $r = -0.30 + 0.35 = 0.05$, so it breaks the equation a little.
- Guess $0.667$: $r = 0$, which is exactly the backward Euler answer.

**Two details.**

- Each entry of $r$ is divided by the matrix diagonal, so small and large
  triangles count alike.
- The data was made with four smaller steps per frame, but this loss uses one large
  step. Obeying it perfectly would still leave about 0.9% error, so the data loss
  remains important.

$\lambda = 3$ was chosen in a short test on validation plates, not on test plates.

### The question we want to answer

FEM data costs time. The equation is free. **Does physics help when there are only a
few simulations to learn from?** We train the GNN on 160 and on 20 plates, with and
without physics.

### Why three seeds

Training starts from random weights. Repeat it, and the result changes a little. If
one method wins by less than this variation, the win means nothing.

**Example.** Errors of 5.0, 5.6 and 5.3% against 5.2, 5.5 and 4.9%: the averages are
5.3 and 5.2, but the ranges overlap. No conclusion is possible.

## 12. PINN: learning from the equation alone (`pinn.py`)

A physics-informed neural network is a small network $\hat\theta(x, y, t)$ for **one**
plate. Nobody tells it the right temperatures. We only check whether it obeys the
heat equation, and correct it until it does.

### Derivatives without a mesh

A neural network is a smooth formula, so *automatic differentiation* gives its exact
derivatives. We put them into the heat equation, written out with the product rule:

$$r = \frac{\partial\hat\theta}{\partial t}
- (1 + \beta\hat\theta)\,\nabla^2\hat\theta - \beta\,\lVert\nabla\hat\theta\rVert^2$$

**Example** in one dimension with $\beta = 0$. Suppose the network currently says
$\hat\theta = x^2 t$. Then $\partial_t\hat\theta = x^2$ and
$\partial_{xx}\hat\theta = 2t$, so $r = x^2 - 2t$.

- At $x = 1$, $t = 0.5$: $r = 0$. The equation holds there.
- At $x = 1$, $t = 0.1$: $r = 0.8$. It does not, so training must change the network.

### The loss

$$\mathcal L = \text{mean}(r^2)\ \text{inside} \;+\; w\cdot\text{mean}(r_b^2)\ \text{on the walls},
\qquad r_b = k\,\nabla\hat\theta\cdot n + \mathrm{Bi}\,\hat\theta$$

with $\mathrm{Bi} = 0$ on insulated walls. The points are new random ones in every step.

### Some conditions can be built in

$$\hat\theta = g(t)\,(1 - x)^2 + x\,\frac{t}{T}\,N(x, y, t)$$

At $x = 0$ the second term vanishes, so $\hat\theta = g(t)$. At $t = 0$ both terms
vanish, because $g(0) = 0$. These two conditions hold exactly, whatever the network $N$ does.

### What made it work

Our first test version stopped improving at 15 to 19% error. Three changes brought it
below 1%. They were not all tested separately, so we cannot say how much each one contributed.

1. **Exact round walls.** The mesh has straight wall pieces, so the wall direction jumps at
   every corner. A smooth network cannot follow that.
2. **A strong boundary loss**, $w = 300$. With a small $w$ the network obeyed the
   equation inside but ignored the cooling.
3. **A smooth heating curve**, without corners in time.

### Result

The final PINN reached 0.69% error after 2.8 minutes, without a single FEM temperature.

![FEM, PINN and the difference](figures/pinn.png)

### Check yourself

1. Why does the PINN need no training data?
2. Why must it be trained again for a new plate?
3. When would you prefer the GNN, and when the PINN?

<details><summary>Answers</summary>

1. The equation, the walls and the start together determine the solution.
2. Shape, Bi, β and heating are fixed inside its loss. They are not inputs.
3. GNN: many different plates. PINN: one plate, no solver and no data.

</details>

## 13. The final exam (`evaluate.py`)

### Three rules for honest results

1. **Test plates are used once, at the end.** Validation plates chose the best weights,
   $\lambda$ and the GNN's inputs, so their errors are slightly too optimistic.
2. **Report all seeds**, with the lowest and highest, not only the best one.
3. **Show a typical example.** The figure shows the plate with the *median* error.

**Example.** For errors 2, 2, 3, 4 and 9, the average is 4 and the median is 3. Showing the
plate with error 2 would look better than the model really is.

### A fair speed comparison

It is easy to make a surrogate look fast by comparing it with a slow solver. Our dataset
FEM uses four small steps per frame and a strict tolerance, because the data must be
accurate. A user who accepts an error of a few percent would not need that.

So we also time FEM with one large step per frame and a loose tolerance. It is about six
times faster than the dataset setting, with an error of about 0.9%. **The surrogate has to be compared with this version.**

We also time the models in two ways:

- **One plate at a time**, as in an interactive tool.
- **20 plates at once**, as in a design study. GPUs are made for this.

The time to create the mesh is left out for all methods. Training time and data generation
are also left out, so a surrogate only pays off when many designs are needed.

**Example (invented numbers).** Preparation takes 60 minutes. FEM needs 100 ms per design and the surrogate
10 ms, so each design saves 90 ms. The surrogate pays off after
$3600 / 0.09 = 40{,}000$ designs.

### Check yourself

1. Why is the validation error not the number for your CV?
2. Why do we time a second, less accurate FEM version?
3. Why might a model have a small one-step error but a large rollout error?

<details><summary>Answers</summary>

1. Validation plates helped to choose the model, so it is slightly tuned to them.
2. A method with 3% error should be compared with a solver at similar accuracy.
3. Errors of single steps can add up over 30 steps.

</details>

## 14. The GNN on a website (`numpy_gnn.py`, `api/predict.py`)

### Training needs PyTorch, predicting does not

PyTorch gives us gradients and the GPU. Once training is finished, the weights are fixed
numbers. Predicting then needs only four operations:

| Operation | Formula |
|---|---|
| Linear layer | $y = xW^T + b$ |
| SiLU activation | $x / (1 + e^{-x})$ |
| LayerNorm | subtract the mean, divide by the standard deviation, scale, shift |
| Sum of messages | sparse matrix times messages |

**Example, SiLU.** For $x = 2$: $2 / (1 + e^{-2}) = 2/1.135 = 1.76$. For $x = -2$:
$-2/(1 + e^{2}) = -0.24$. Positive values pass almost unchanged, negative ones are
nearly switched off.

**Example, LayerNorm.** $(1, 2, 3)$ has mean 2 and standard deviation 0.816, so it becomes
$(-1.22, 0, 1.22)$ before scaling and shifting. This keeps the numbers in a healthy range.

**Example, summing messages.** Node 1 receives messages 5 and 2, node 2 receives 4. With one
row per node and one column per message:

```math
\begin{bmatrix} 1 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix}
\begin{bmatrix} 5 \\ 2 \\ 4 \end{bmatrix}
= \begin{bmatrix} 7 \\ 4 \end{bmatrix}
```

`export.py` runs both versions on all test plates and stops if they differ.

### What happens when someone moves a channel

1. The page sends positions, sizes, cooling and heating as JSON.
2. The function checks every number, because anything can arrive from the internet.
3. It creates the mesh and runs the GNN and FEM.
4. It returns nodes, triangles and both temperatures for all 31 frames.
5. The browser colours every pixel by mixing the values at the three corners of its triangle.
   These are the same linear shape functions as in section 4.

### Check yourself

1. Why is PyTorch not needed for predictions?
2. Why does the function check its input again, although the page already does?

<details><summary>Answers</summary>

1. No gradients are needed any more, only fixed matrix operations.
2. Anyone can send a request directly, without using the page.

</details>

## 15. Results and what they mean

Error over the whole simulation, average of three seeds (lowest to highest seed):

| Model | New layouts | Slots |
|---|---|---|
| **GNN + physics, 160 plates** | **2.4%** (2.3 to 2.5) | **3.3%** (3.3 to 3.4) |
| GNN, 160 plates | 2.6% (2.4 to 2.7) | 3.4% (3.2 to 3.5) |
| GNN + physics, 20 plates | 4.9% (4.8 to 4.9) | 7.1% (6.9 to 7.4) |
| GNN, 20 plates | 4.9% (4.4 to 5.2) | 7.3% (7.1 to 7.4) |
| DeepONet, 160 plates | 7.0% (6.9 to 7.2) | 7.7% (7.4 to 8.0) |
| GNN without messages (one seed) | 62.9% | 63.1% |
| *Average training temperature* | *35.3%* | *33.0%* |

![Errors of all models](figures/comparison.png)

![Plates with the median GNN error](figures/examples.png)

### The GNN learned a local rule

The slots error (3.3%) is only a little higher than the error on new layouts (2.4%). The GNN sees
neighbours, distances and temperature differences, and these look similar next to a round
channel and next to a slot. This also explains why 20 plates are enough for 4.9%: each
plate contains about 270 nodes x 30 steps = 8,100 small examples of the same rule.

### Did physics help? We cannot say that it did

This was our main question in section 11. With 160 plates, the average is slightly lower with
physics, but the seed ranges overlap: 2.3 to 2.5 against 2.4 to 2.7. With 20 plates, both
averages on new layouts are 4.9%.

**Example: how convincing are 14 wins out of 20?** With 160 training plates, physics was
better on 14 of the 20 test plates. If both models were equally good, each plate would be a coin flip.
The chance of 14 or more heads in 20 flips is 5.8%. That is a hint, not proof.

A possible reason: the FEM data already obeys the equation, so the physics loss mostly
repeats what the data says. It could matter more on plates **without** FEM data. We did
not test this.

### Is the surrogate faster?

| Method | Time per plate | Error |
|---|---|---|
| FEM, dataset setting | 311 ms | reference |
| FEM, large steps | 52 ms | 0.9% |
| GNN, one plate | 26 ms | 2.4% |
| GNN, 20 plates at once | 9.4 ms | 2.4% |
| DeepONet, 20 plates at once | 0.8 ms | 7.0% |

Compared with fast FEM, the GNN is 2 times faster for one plate and 5.5 times faster for
20 at once. It is also less accurate, and it used a GPU while FEM used one CPU thread.

**Example: when does it pay off?** Making the data took 210 s and training one GNN about
144 s, together 354 s. Each plate saves $52 - 9.4 = 42.6$ ms. So it pays off after
$354 / 0.0426 \approx 8{,}300$ plates. For a small 2D problem, FEM is often the better choice.
The balance changes for problems where one simulation takes minutes or hours.

### What we did not show

- Only 2D, one plate size and one kind of physics.
- Cooling, conductivity and heating stayed inside the training range.
- Only 20 plates per test group. The worst slot plate has an error of 7.9%.

## 16. Questions an interviewer may ask

Try to answer in your own words first. The section number shows where to look.

1. **Why a GNN and not a CNN?** The meshes are irregular and differ from plate to plate. A CNN
   needs a regular grid. *(8)*
2. **How does your GNN relate to FEM?** Both add up contributions from neighbouring nodes. FEM uses
   a fixed formula, the GNN learns it. *(8)*
3. **What went wrong during the project?** The first GNN did not learn. We tested causes and found
   that it needed the temperature difference between neighbours as an input. *(8)*
4. **How do you know the solver is right?** It matches a hand calculation and two exact solutions,
   and a finer mesh changes little. *(5)*
5. **How did you avoid data leakage?** Whole simulations were split, not nodes or time steps. *(7)*
6. **Why does the error not explode over 30 steps?** Noisy training inputs teach the model to repair
   small errors, and heat flow itself smooths them out. *(10)*
7. **What is the difference between a PINN and a surrogate?** The PINN solves one problem from its
   equation. The surrogate answers many new problems without retraining. *(12)*
8. **Is your model better than FEM?** Not in general. It is faster for many designs, but less
   accurate. *(15)*
9. **What would you do next?** Test the physics loss on plates without FEM data, then move to 3D,
   where FEM is slow and a surrogate is worth more. *(15)*

## References

- P.-O. Persson, G. Strang, *A Simple Mesh Generator in MATLAB*, SIAM Review, 2004.
- T. Pfaff et al., *Learning Mesh-Based Simulation with Graph Networks*, ICLR 2021.
- L. Lu et al., *Learning nonlinear operators via DeepONet*, Nature Machine Intelligence, 2021.
- M. Raissi et al., *Physics-informed neural networks*, Journal of Computational Physics, 2019.
